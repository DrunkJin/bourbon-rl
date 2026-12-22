//! Writes a policy as an ONNX model, which game engines, browsers, and robots can run. The format is
//! a protocol buffer; field numbers are those of onnx.proto.

use crate::policy::Policy;

const FLOAT: u64 = 1;
const INT64: u64 = 7;

/// A protocol buffer message under construction.
#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut x: u64) {
        while x >= 128 {
            self.0.push(x as u8 | 128);
            x >>= 7;
        }
        self.0.push(x as u8);
    }
    fn int(mut self, field: u64, x: u64) -> Self {
        self.varint(field << 3);
        self.varint(x);
        self
    }
    fn bytes(mut self, field: u64, x: &[u8]) -> Self {
        self.varint(field << 3 | 2);
        self.varint(x.len() as u64);
        self.0.extend_from_slice(x);
        self
    }
    fn text(self, field: u64, x: &str) -> Self {
        self.bytes(field, x.as_bytes())
    }
    fn message(self, field: u64, x: Message) -> Self {
        self.bytes(field, &x.0)
    }
}

fn tensor(name: &str, dims: &[usize], kind: u64, data: Vec<u8>) -> Message {
    let m = dims.iter().fold(Message::default(), |m, d| m.int(1, *d as u64));
    m.int(2, kind).text(8, name).bytes(9, &data)
}
fn floats(x: impl IntoIterator<Item = f32>) -> Vec<u8> {
    x.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// `attributes` are whole numbers.
fn node(kind: &str, inputs: &[&str], outputs: &[&str], attributes: &[(&str, u64)]) -> Message {
    let m = inputs.iter().fold(Message::default(), |m, x| m.text(1, x));
    let m = outputs.iter().fold(m, |m, x| m.text(2, x)).text(3, outputs[0]).text(4, kind);
    attributes.iter().fold(m, |m, (name, x)| m.message(5, Message::default().text(1, name).int(3, *x).int(20, 2)))
}

/// A table of floats with any number of rows.
fn table(name: &str, columns: usize) -> Message {
    let shape = Message::default()
        .message(1, Message::default().text(2, "batch"))
        .message(1, Message::default().int(1, columns as u64));
    let kind = Message::default().message(1, Message::default().int(1, FLOAT).message(2, shape));
    Message::default().text(1, name).message(2, kind)
}

/// The best actions, as `Policy::act` gives them: "obs" (batch x observations, not normalized) to
/// "action" (batch x actions). A choice is the index of the chosen option, as a float.
pub fn write(p: &Policy) -> Vec<u8> {
    let (mut nodes, mut data) = (vec![], vec![]);
    let no = p.obs_dim();
    data.push(tensor("mean", &[no], FLOAT, floats(p.norm.mean.iter().map(|x| *x as f32))));
    data.push(tensor("scale", &[no], FLOAT, floats(p.norm.var.iter().map(|v| 1.0 / (v.sqrt() as f32 + 1e-3)))));
    data.push(tensor("low", &[], FLOAT, floats([-10.0])));
    data.push(tensor("high", &[], FLOAT, floats([10.0])));
    nodes.push(node("Sub", &["obs", "mean"], &["centered"], &[]));
    nodes.push(node("Mul", &["centered", "scale"], &["scaled"], &[]));
    nodes.push(node("Clip", &["scaled", "low", "high"], &["x0"], &[]));
    let (sizes, mut at) = (&p.actor.sizes, 0);
    let layers = sizes.len() - 1;
    for l in 0..layers {
        let (ni, no) = (sizes[l], sizes[l + 1]);
        let (w, b) = (format!("w{l}"), format!("b{l}"));
        let end = at + ni * no;
        data.push(tensor(&w, &[ni, no], FLOAT, floats(p.actor.params[at..end].iter().copied())));
        data.push(tensor(&b, &[no], FLOAT, floats(p.actor.params[end..end + no].iter().copied())));
        at = end + no;
        let last = l + 1 == layers;
        let out = match (last, p.choices.is_empty()) {
            (true, true) => "action".to_string(),
            (true, false) => "scores".to_string(),
            _ => format!("y{l}"),
        };
        nodes.push(node("Gemm", &[&format!("x{l}"), &w, &b], &[&out], &[]));
        if !last {
            nodes.push(node("Tanh", &[&out], &[&format!("x{}", l + 1)], &[]));
        }
    }
    if !p.choices.is_empty() {
        let sizes = p.choices.iter().flat_map(|c| (*c as i64).to_le_bytes()).collect();
        data.push(tensor("options", &[p.choices.len()], INT64, sizes));
        let name = |s: &str| (0..p.choices.len()).map(|k| format!("{s}{k}")).collect::<Vec<_>>();
        let (scores, best) = (name("scores"), name("best"));
        let s: Vec<&str> = scores.iter().map(|x| x.as_str()).collect();
        let b: Vec<&str> = best.iter().map(|x| x.as_str()).collect();
        nodes.push(node("Split", &["scores", "options"], &s, &[("axis", 1)]));
        for (s, b) in s.iter().zip(&b) {
            nodes.push(node("ArgMax", &[s], &[b], &[("axis", 1), ("keepdims", 1)]));
        }
        nodes.push(node("Concat", &b, &["picked"], &[("axis", 1)]));
        nodes.push(node("Cast", &["picked"], &["action"], &[("to", FLOAT)]));
    }
    let graph = nodes.into_iter().fold(Message::default(), |m, x| m.message(1, x)).text(2, "policy");
    let graph = data.into_iter().fold(graph, |m, x| m.message(5, x));
    let graph = graph.message(11, table("obs", no)).message(12, table("action", p.act_dim()));
    // Old enough for most programs that read ONNX, new enough for all operators above.
    let operators = Message::default().text(1, "").int(2, 17);
    Message::default().int(1, 8).text(2, "bourbon").message(7, graph).message(8, operators).0
}
