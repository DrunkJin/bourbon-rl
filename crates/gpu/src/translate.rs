//! From WGSL to CUDA C++. Covers what the programs of bourbon_core use, and names anything else in
//! its error. A program becomes a struct: private variables and buffers are its members, functions
//! its methods, so every thread has its own copy.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt::Write;
use wgpu::naga::{proc::TypeResolution, valid, *};

type R<T> = Result<T, String>;

pub struct Translated {
    pub source: String,
    /// Entry points and the sizes of their groups.
    pub groups: Vec<(String, [u32; 3])>,
}

/// Source of a program for NVRTC. Kernel `name` takes one struct: a pointer for each buffer in
/// binding order, then the uniform slot.
pub fn cuda(source: &str) -> R<Translated> {
    let module = front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    let w = Writer { m: &module, info: &info };
    let mut s = String::from(include_str!("cuda.h"));
    w.program(&mut s)?;
    let groups = module.entry_points.iter().map(|e| (e.name.clone(), e.workgroup_size)).collect();
    Ok(Translated { source: s, groups })
}

struct Writer<'a> {
    m: &'a Module,
    info: &'a valid::ModuleInfo,
}

/// A function and what is known about its expressions.
struct Scope<'a> {
    f: &'a Function,
    info: &'a valid::FunctionInfo,
    /// Expressions whose value has a name.
    named: RefCell<HashSet<Handle<Expression>>>,
}

fn no<T>(what: impl std::fmt::Debug) -> R<T> {
    Err(format!("the CUDA translation lacks {what:?}"))
}

fn scalar(s: Scalar) -> R<&'static str> {
    Ok(match (s.kind, s.width) {
        (ScalarKind::Float, 4) => "float",
        (ScalarKind::Uint, 4) => "u32",
        (ScalarKind::Sint, 4) => "int",
        (ScalarKind::Bool, _) => "bool",
        _ => return no(s),
    })
}

fn literal(l: Literal) -> R<String> {
    Ok(match l {
        Literal::F32(x) => format!("({x:e}f)"),
        Literal::U32(x) => format!("{x}u"),
        Literal::I32(i32::MIN) => "(-2147483647 - 1)".into(),
        Literal::I32(x) => format!("({x})"),
        Literal::Bool(x) => x.to_string(),
        _ => return no(l),
    })
}

impl Writer<'_> {
    fn ty(&self, h: Handle<Type>) -> R<String> {
        self.inner(&self.m.types[h].inner, h.index())
    }
    fn inner(&self, t: &TypeInner, index: usize) -> R<String> {
        Ok(match t {
            TypeInner::Scalar(s) => scalar(*s)?.into(),
            TypeInner::Vector { size, scalar: s } => format!("vec<{}, {}>", scalar(*s)?, *size as u32),
            TypeInner::Matrix { columns, rows, .. } => format!("mat<{}, {}>", *columns as u32, *rows as u32),
            TypeInner::Array { base, size: ArraySize::Constant(n), .. } => format!("arr<{}, {n}>", self.ty(*base)?),
            TypeInner::Struct { .. } => format!("S{index}"),
            _ => return no(t),
        })
    }
    fn global(&self, h: Handle<GlobalVariable>) -> String {
        format!("g{}_{}", h.index(), self.m.global_variables[h].name.as_deref().unwrap_or(""))
    }
    fn function(&self, h: Handle<Function>) -> String {
        format!("f{}_{}", h.index(), self.m.functions[h].name.as_deref().unwrap_or(""))
    }

    fn program(&self, s: &mut String) -> R<()> {
        for (h, t) in self.m.types.iter() {
            if let TypeInner::Struct { members, .. } = &t.inner {
                writeln!(s, "struct S{} {{", h.index()).unwrap();
                for (i, m) in members.iter().enumerate() {
                    writeln!(s, "    {} m{i};", self.ty(m.ty)?).unwrap();
                }
                s.push_str("};\n");
            }
        }
        s.push_str("struct Program {\n");
        for (h, g) in self.m.global_variables.iter() {
            let name = self.global(h);
            match g.space {
                AddressSpace::Storage { .. } => {
                    let TypeInner::Array { base, size: ArraySize::Dynamic, .. } = self.m.types[g.ty].inner else {
                        return no("a storage buffer that is not one array");
                    };
                    writeln!(s, "    {}* {name};", self.ty(base)?).unwrap();
                }
                AddressSpace::Uniform => writeln!(s, "    {} {name};", self.ty(g.ty)?).unwrap(),
                AddressSpace::Private => {
                    let init = g.init.map_or(Ok("{}".into()), |i| self.constant(i))?;
                    writeln!(s, "    {} {name} = {init};", self.ty(g.ty)?).unwrap();
                }
                _ => return no(g.space),
            }
        }
        for (h, f) in self.m.functions.iter() {
            self.method(s, &self.function(h), Scope { f, info: &self.info[h], named: RefCell::default() })?;
        }
        for (i, e) in self.m.entry_points.iter().enumerate() {
            self.method(s, &format!("e{i}"), Scope { f: &e.function, info: self.info.get_entry_point(i), named: RefCell::default() })?;
        }
        s.push_str("};\n");
        for (i, e) in self.m.entry_points.iter().enumerate() {
            self.kernel(s, i, e)?;
        }
        Ok(())
    }

    fn kernel(&self, s: &mut String, i: usize, e: &EntryPoint) -> R<()> {
        let info = self.info.get_entry_point(i);
        let mut used: Vec<_> = self.m.global_variables.iter().filter(|(h, g)| g.binding.is_some() && !info[*h].is_empty())
            .map(|(h, g)| (g.binding.as_ref().unwrap().binding, h)).collect();
        used.sort();
        // Every binding of the group has its place in the struct, used or not.
        let most = self.m.global_variables.iter().filter_map(|(_, g)| Some(g.binding.as_ref()?.binding)).max().unwrap_or(0);
        writeln!(s, "struct Args_{} {{", e.name).unwrap();
        (1..=most).for_each(|b| writeln!(s, "    void* b{b};").unwrap());
        let slot = used.iter().find(|(b, _)| *b == 0);
        if let Some((_, h)) = slot {
            writeln!(s, "    {} b0;", self.ty(self.m.global_variables[*h].ty)?).unwrap();
        }
        writeln!(s, "}};\nextern \"C\" __global__ void {}(Args_{} a) {{\n    Program p;", e.name, e.name).unwrap();
        for (b, h) in &used {
            let name = self.global(*h);
            if *b == 0 {
                writeln!(s, "    p.{name} = a.b0;").unwrap();
            } else {
                writeln!(s, "    p.{name} = (decltype(p.{name}))a.b{b};").unwrap();
            }
        }
        for arg in &e.function.arguments {
            if arg.binding != Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)) {
                return no(&arg.binding);
            }
        }
        let id = if e.function.arguments.is_empty() { "" } else {
            "{{blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z}}"
        };
        writeln!(s, "    p.e{i}({id});\n}}").unwrap();
        Ok(())
    }

    fn method(&self, s: &mut String, name: &str, x: Scope) -> R<()> {
        let result = x.f.result.as_ref().map_or(Ok("void".into()), |r| self.ty(r.ty))?;
        let args = x.f.arguments.iter().enumerate().map(|(i, a)| Ok(format!("{} a{i}", self.ty(a.ty)?)));
        writeln!(s, "FN {result} {name}({}) {{", args.collect::<R<Vec<_>>>()?.join(", ")).unwrap();
        for (h, l) in x.f.local_variables.iter() {
            let init = l.init.map_or(Ok("{}".into()), |i| self.expr(&x, i))?;
            writeln!(s, "    {} l{} = {init};", self.ty(l.ty)?, h.index()).unwrap();
        }
        self.block(s, &x, &x.f.body)?;
        s.push_str("}\n");
        Ok(())
    }

    fn block(&self, s: &mut String, x: &Scope, block: &Block) -> R<()> {
        for statement in block.iter() {
            match statement {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if x.info[h].ty.inner_with(&self.m.types).pointer_space().is_none() {
                            writeln!(s, "const auto e{} = {};", h.index(), self.whole(x, h)?).unwrap();
                            x.named.borrow_mut().insert(h);
                        }
                    }
                }
                Statement::Block(b) => {
                    s.push_str("{\n");
                    self.block(s, x, b)?;
                    s.push_str("}\n");
                }
                Statement::If { condition, accept, reject } => {
                    writeln!(s, "if ({}) {{", self.expr(x, *condition)?).unwrap();
                    self.block(s, x, accept)?;
                    if !reject.is_empty() {
                        s.push_str("} else {\n");
                        self.block(s, x, reject)?;
                    }
                    s.push_str("}\n");
                }
                Statement::Switch { selector, cases } => {
                    writeln!(s, "switch ({}) {{", self.expr(x, *selector)?).unwrap();
                    for c in cases {
                        match c.value {
                            SwitchValue::I32(v) => writeln!(s, "case {v}: {{").unwrap(),
                            SwitchValue::U32(v) => writeln!(s, "case {v}u: {{").unwrap(),
                            SwitchValue::Default => s.push_str("default: {\n"),
                        }
                        self.block(s, x, &c.body)?;
                        s.push_str(if c.fall_through { "}\n" } else { "break;\n}\n" });
                    }
                    s.push_str("}\n");
                }
                Statement::Loop { body, continuing, break_if } => {
                    // The end of a round comes before the next one, where `continue` leads to.
                    s.push_str("for (bool again = false;; again = true) {\nif (again) {\n");
                    self.block(s, x, continuing)?;
                    if let Some(b) = break_if {
                        writeln!(s, "if ({}) break;", self.expr(x, *b)?).unwrap();
                    }
                    s.push_str("}\n");
                    self.block(s, x, body)?;
                    s.push_str("}\n");
                }
                Statement::Break => s.push_str("break;\n"),
                Statement::Continue => s.push_str("continue;\n"),
                Statement::Return { value: None } => s.push_str("return;\n"),
                Statement::Return { value: Some(v) } => writeln!(s, "return {};", self.expr(x, *v)?).unwrap(),
                Statement::Store { pointer, value } => {
                    writeln!(s, "{} = {};", self.expr(x, *pointer)?, self.expr(x, *value)?).unwrap()
                }
                Statement::Call { function, arguments, result } => {
                    if let Some(r) = result {
                        write!(s, "const auto e{} = ", r.index()).unwrap();
                    }
                    let args = arguments.iter().map(|a| self.expr(x, *a)).collect::<R<Vec<_>>>()?;
                    writeln!(s, "{}({});", self.function(*function), args.join(", ")).unwrap();
                }
                other => return no(other),
            }
        }
        Ok(())
    }

    /// An expression by name if it has one. Pointers have none: they are written out as places.
    fn expr(&self, x: &Scope, h: Handle<Expression>) -> R<String> {
        if x.named.borrow().contains(&h) { Ok(format!("e{}", h.index())) } else { self.whole(x, h) }
    }

    fn whole(&self, x: &Scope, h: Handle<Expression>) -> R<String> {
        let go = |h: &Handle<Expression>| self.expr(x, *h);
        let of = |h: Handle<Expression>| x.info[h].ty.inner_with(&self.m.types);
        Ok(match &x.f.expressions[h] {
            Expression::FunctionArgument(i) => format!("a{i}"),
            Expression::GlobalVariable(g) => self.global(*g),
            Expression::LocalVariable(l) => format!("l{}", l.index()),
            Expression::CallResult(_) => format!("e{}", h.index()),
            Expression::Load { pointer } => go(pointer)?,
            Expression::Access { base, index } => format!("{}[{}]", go(base)?, go(index)?),
            Expression::AccessIndex { base, index } => {
                let t = match of(*base) {
                    TypeInner::Pointer { base, .. } => &self.m.types[*base].inner,
                    t => t,
                };
                let field = matches!(t, TypeInner::Struct { .. });
                if field { format!("{}.m{index}", go(base)?) } else { format!("{}[{index}]", go(base)?) }
            }
            Expression::Splat { size, value } => format!("splat<{}>({})", *size as u32, go(value)?),
            Expression::Swizzle { size, vector, pattern } => {
                let (v, TypeInner::Vector { scalar: s, .. }) = (go(vector)?, of(*vector)) else { return no("this swizzle") };
                let parts: Vec<_> = pattern[..*size as usize].iter().map(|c| format!("{v}[{}]", *c as u32)).collect();
                format!("vec<{}, {}>{{{{{}}}}}", scalar(*s)?, *size as u32, parts.join(", "))
            }
            Expression::Unary { op, expr } => {
                let sign = match op {
                    UnaryOperator::Negate => "-",
                    UnaryOperator::LogicalNot => "!",
                    UnaryOperator::BitwiseNot => "~",
                };
                format!("({sign}{})", go(expr)?)
            }
            Expression::Binary { op: BinaryOperator::Modulo, left, right }
                if of(*left).scalar_kind() == Some(ScalarKind::Float) =>
            {
                format!("fmodf({}, {})", go(left)?, go(right)?)
            }
            Expression::Binary { op, left, right } => {
                let sign = match op {
                    BinaryOperator::Add => "+",
                    BinaryOperator::Subtract => "-",
                    BinaryOperator::Multiply => "*",
                    BinaryOperator::Divide => "/",
                    BinaryOperator::Modulo => "%",
                    BinaryOperator::Equal => "==",
                    BinaryOperator::NotEqual => "!=",
                    BinaryOperator::Less => "<",
                    BinaryOperator::LessEqual => "<=",
                    BinaryOperator::Greater => ">",
                    BinaryOperator::GreaterEqual => ">=",
                    BinaryOperator::And => "&",
                    BinaryOperator::ExclusiveOr => "^",
                    BinaryOperator::InclusiveOr => "|",
                    BinaryOperator::LogicalAnd => "&&",
                    BinaryOperator::LogicalOr => "||",
                    BinaryOperator::ShiftLeft => "<<",
                    BinaryOperator::ShiftRight => ">>",
                };
                format!("({} {sign} {})", go(left)?, go(right)?)
            }
            Expression::Select { condition, accept, reject } => {
                format!("select_({}, {}, {})", go(condition)?, go(accept)?, go(reject)?)
            }
            Expression::Relational { fun: RelationalFunction::All, argument } => format!("all_({})", go(argument)?),
            Expression::Relational { fun: RelationalFunction::Any, argument } => format!("any_({})", go(argument)?),
            Expression::Math { fun, arg, arg1, arg2, arg3: None } => {
                let args = [Some(arg), arg1.as_ref(), arg2.as_ref()].into_iter().flatten().map(go).collect::<R<Vec<_>>>()?;
                format!("{}_({})", math(*fun)?, args.join(", "))
            }
            Expression::As { expr, target } => format!("cast<{}>({})", scalar(*target)?, go(expr)?),
            Expression::Bitcast { expr, ty } => format!("bits<{}>({})", self.ty(*ty)?, go(expr)?),
            other => self.plain(other, &x.f.expressions, &|h| self.expr(x, h), &|h| &x.info[h].ty)?,
        })
    }

    /// Expressions that constants consist of too.
    fn plain<'b>(
        &'b self, e: &Expression, all: &Arena<Expression>, go: &dyn Fn(Handle<Expression>) -> R<String>,
        of: &dyn Fn(Handle<Expression>) -> &'b TypeResolution,
    ) -> R<String> {
        Ok(match e {
            Expression::Literal(l) => literal(*l)?,
            Expression::Constant(c) => self.constant(self.m.constants[*c].init)?,
            Expression::ZeroValue(t) => format!("{}{{}}", self.ty(*t)?),
            Expression::Compose { ty, components } => {
                let flat = matches!(self.m.types[*ty].inner, TypeInner::Vector { .. });
                let mut parts = vec![];
                for c in components {
                    let text = go(*c)?;
                    match of(*c).inner_with(&self.m.types) {
                        TypeInner::Vector { size, .. } if flat => {
                            parts.extend((0..*size as u32).map(|i| format!("{text}[{i}]")));
                        }
                        _ => parts.push(text),
                    }
                }
                let one = matches!(self.m.types[*ty].inner, TypeInner::Struct { .. });
                let (open, close) = if one { ("{", "}") } else { ("{{", "}}") };
                format!("{}{open}{}{close}", self.ty(*ty)?, parts.join(", "))
            }
            Expression::Splat { size, value } => format!("splat<{}>({})", *size as u32, go(*value)?),
            _ => return no((e, all.len())),
        })
    }
    fn constant(&self, h: Handle<Expression>) -> R<String> {
        let all = &self.m.global_expressions;
        self.plain(&all[h], all, &|h| self.constant(h), &|h| &self.info[h])
    }
}

fn math(f: MathFunction) -> R<&'static str> {
    use MathFunction as M;
    Ok(match f {
        M::Abs => "abs", M::Min => "min", M::Max => "max", M::Clamp => "clamp",
        M::Cos => "cos", M::Sin => "sin", M::Tan => "tan", M::Tanh => "tanh",
        M::Acos => "acos", M::Asin => "asin", M::Atan => "atan", M::Atan2 => "atan2",
        M::Ceil => "ceil", M::Floor => "floor", M::Round => "round", M::Fract => "fract", M::Trunc => "trunc",
        M::Exp => "exp", M::Log => "log", M::Pow => "pow", M::Sqrt => "sqrt", M::InverseSqrt => "inverseSqrt",
        M::Dot => "dot", M::Cross => "cross", M::Length => "length", M::Normalize => "normalize",
        M::Sign => "sign", M::Fma => "fma", M::Mix => "mix", M::Transpose => "transpose",
        _ => return no(f),
    })
}
