# Bourbon

[English](README.md)

세계를 만들고, 그 안의 무엇이든 학습시키고, 그 과정을 브라우저로 보는 강화학습 시뮬레이터입니다.
로봇, 자동차, 2D 게임, 여러 에이전트의 대결을 같은 방법으로 다룹니다.
물리 엔진, 신경망, PPO, 렌더러, 동영상 인코더를 모두 Rust로 직접 작성했습니다. GPU 없이도 돌고, 있으면 씁니다.

<p align="center">
  <img src="docs/media/biped.gif" width="24%" alt="A two-legged character walking">
  <img src="docs/media/jump.gif" width="24%" alt="A 2D platform game player jumping across gaps">
  <img src="docs/media/tag.gif" width="24%" alt="A tagger hunting two runners among pillars">
  <img src="docs/media/car.gif" width="24%" alt="A car steering to a goal">
</p>

```python
import bourbon as bb

run = bb.train("cartpole", preset="quick", live=True)   # 학습 과정이 브라우저에 열립니다
run.show()                                              # 학습된 결과 보기
```

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DrunkJin/bourbon-rl/blob/main/examples/colab.ipynb) 설치 없이 브라우저에서 첫 학습을 해볼 수 있습니다.

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/cocoyachi/bourbon-rl-build-train-and-test-a-simulator) 게임 만들기, 달리기를 배우는 로봇, MuJoCo와의 비교 시험, NVIDIA GPU까지 한 번에 봅니다(영어).

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/cocoyachi/car-soccer-four-cars-learn-by-self-play) 2대2 자동차 축구: 자동차 네 대가 자기들끼리 겨루며 축구를 배우는 과정을 지켜봅니다(영어).

## 설치

Windows(x86-64), Linux(x86-64, ARM), Apple 칩 Mac에서 됩니다. Python 3.9 이상이 필요합니다.

```sh
pip install bourbon-rl
bourbon new my_task.py && python my_task.py      # 작동하는 예제 파일로 시작
bourbon new game.py --example pong               # 아래 예제 중 하나로 시작
```

## 내 과제 학습시키기

세계와 과제를 한 파일에 적습니다. 모든 값은 환경 여러 개를 한꺼번에 담은 numpy 배열입니다.

```python
import numpy as np
import bourbon as bb

world = bb.World("cart", dt=0.01, ground=False)
cart = world.body("cart").slide("x", axis="x", limits=(-2, 2)).box((.3, .2, .1), mass=1)
cart.body("pole").hinge("tilt", axis="y").capsule((0, 0, 0), (0, 0, .8), radius=.03, mass=.1)
world.motor("x", force=20)

@bb.task(world, control_hz=50, seconds=10)
class Balance:
    def reset(self, s, rng):
        s.set("tilt", rng.uniform(-.05, .05, s.n))
    def observe(self, s):
        return [s.q, s.v]
    def reward(self, s):
        return 1 - np.abs(s.angle("tilt"))
    def terminated(self, s):
        return np.abs(s.angle("tilt")) > .4

bb.show(world)                  # 학습 전에 만든 세계를 눈으로 확인
bb.check(Balance)               # 흔한 실수를 찾아 줍니다
run = bb.train(Balance, live=True)
```

- **2D**: `world.body("body", planar=True)`로 x-z 평면에 묶습니다. 예제: [examples/hopper_2d.py](examples/hopper_2d.py)
- **3D**: `world.body("body", free=True)`
- **고정된 벽과 발판**: `world.fixed.box(...)`
- **튕김**: 도형에 `bounce=0.8`
- **메시**: `.mesh("part.stl", mass=1, scale=.001)`. STL, OBJ, MSH 파일이나 점 배열을 받습니다. 꼭짓점이 최대 64개인 볼록 껍질로 부딪히므로
  오목한 곳은 메워집니다. 속이 빈 물체는 여러 메시로 나누어 주세요. 끝이 평평한 원기둥은 `.cylinder(시작, 끝, radius=r)`입니다.
- **선택하는 행동**: 과제에 `choices = {"move": ["left", "stay", "right"]}`를 적고 `s.chose("move", "left")`로 읽습니다.
- **모터 없이 밀기**: `control`에서 `s.push("player", force)`. 힘은 제어 한 번(1/`control_hz`초) 동안 그대로이므로, 빳빳한 스프링과 감쇠는 `servo`나 관절의 `damping=`에 맡기세요
- **여러 에이전트**: `@bb.task(world, agents=2)`. 신경망 하나가 모든 에이전트를 맡아 자기 자신과 겨룹니다. 한쪽이 얻는 만큼 다른 쪽이 잃는 과제라면 학습 중에 무작위 상대와 겨룬 점수를 보여 줍니다. `bb.evaluate(Duel, [run, "random"])`으로 두 정책을 붙입니다.
- **역할별 신경망**: `@bb.task(world, roles={"tagger": 1, "runner": 2})`. 역할마다 관측, 행동, 보상, 신경망이 따로입니다. 예제: [examples/tag.py](examples/tag.py)
- **지형**: `world.terrain(heights, cell=0.1)`
- **URDF**: `bb.load_urdf("robot.urdf")`. 충돌 메시와 `package://` 경로도 읽습니다. 지원하지 않는 요소는 오류를 내고, 빼고 읽은 것은 경고로 알립니다.
- **MuJoCo 파일**: `bb.load_mjcf("robot.xml", keyframe="home")`. 모터와 접촉 규칙, 키프레임까지 가져옵니다. 행동 -1~1은 모터의 조종 범위
  전체이고, 0이면 서보가 시작 자세를 지킵니다. Gymnasium의 Ant, Half Cheetah, Hopper, Walker, Humanoid 파일로 질량, 자세, 관절 가속도,
  부딪히는 도형 쌍이 MuJoCo와 같은지 시험했습니다. 메시는 MuJoCo처럼 볼록 껍질로 부딪힙니다. 텐던, 볼 관절, equality처럼 지원하지 않는 요소는 한 번에 모아 오류로
  알려 주고, `strict=False`면 빼고 불러옵니다. 접촉은 여기서는 단단하고 MuJoCo에서는 무르므로, 접촉이 있는 움직임은 비슷하지만 같지는
  않고, 정책은 일부만 옮겨집니다. Gymnasium 과제를 여기서 학습한 정책이 MuJoCo에서 낸 점수는 여기 점수의 52 %(Half Cheetah), 18 %(Hopper),
  15 %(Walker)였으니, 정책을 쓸 곳에서 학습하세요. 파일의 `integrator`는 읽지 않습니다. 4차 방법은 `world.integrator = "rk4"`입니다(CPU만). 바닥이 없는 파일에는 `ground=True`로 바닥을 깝니다. 관절 위치는 파일의 자세를 0으로 셉니다. MuJoCo는 관절의 `ref`를 더하므로
  (Hopper의 `rootz`는 거기서 1.25로 시작합니다) 양쪽에서 쓸 정책이면 `observe`에서 더하세요. 예제: [examples/hound.py](examples/hound.py)
- **관절의 마찰과 스프링**: `.hinge("knee", friction=.1, stiffness=20, rest=.3)`. `friction`보다 작은 토크로는 관절이 움직이지 않습니다.
- **매번 다른 자리의 고정 발판**: 관절 없이 `world.body("pad").box((2, 1, .2))`로 만들고 `reset`에서 `s.place("pad", 위치)`를 부릅니다. 무엇이 부딪혀도 움직이지 않습니다.
- **움직이는 발판**: 같은 물체를 `control`에서 `s.move("pad", position=path(s.time + s.dt))` 또는 `velocity=속도`로 움직입니다. 정해진 길을 정확히 따라가고 위에 있는 것을 실어 나릅니다.
- **대부분 가만히 있는 물체가 많을 때**: `bb.World(sleep=True)`. 자기 관절이 없는 자유 물체가 0.5초 동안 1 mm/s보다 느리면 잠들고, 서로 닿아 있는 것들은 함께 잠듭니다. 자는 동안에는 자리가 비트 단위로 그대로이고 계산이 훨씬 적게 듭니다. 깨어 있는 것이 닿거나, `s.push`로 힘을 주거나, 그 세계를 리셋하거나 쓰거나, `s.place`/`s.move`로 물체를 옮기면 같은 걸음에 깹니다. 관절이 있는 물체와 거기에 닿은 물체는 자지 않습니다. M1에서 16개 세계, 스레드 하나로 잰 걸음당 시간은 멈춘 상자 16개 더미가 21.6 → 5.4 µs, 걷는 네발 로봇 옆에 멈춘 물체 12개가 있는 장면이 17.0 → 8.7 µs입니다(로봇만 있으면 3.7 µs). 무너지는 중인 더미는 18.9 → 19.0 µs로 거의 그대로입니다. 중력이 있으면 고정된 것에 (직접, 또는 함께 자는 물체를 거쳐) 얹혀 있는 것만 잡니다. 결과가 달라지므로 기본은 꺼져 있습니다. 자는 물체는 완전히 멈추고, 같은 세계의 다른 물체는 풀이 오차 범위에서 값이 달라집니다. 겨우 움직이는 것은 아주 멈춥니다. 예를 들어 다른 공 꼭대기에서 1 µm 비켜 얹힌 공은 재우지 않으면 4초 안에 굴러떨어지지만 재우면 그대로 있습니다. `sleep=0.01`처럼 숫자를 주면 멈춘 것으로 보는 속도(m/s)가 됩니다. `integrator="rk4"`와는 함께 쓸 수 없고, GPU에서는 아무것도 자지 않습니다. MuJoCo와 게임 엔진들에도 같은 기능이 있으며, 그쪽과 속도를 비교하지는 않았습니다.
- **접촉과 던지기**: `s.touching("ball", "hand")`는 닿았는지, `s.contact("ball", "hand")`는 힘을 줍니다. 바닥의 이름은 `"world"`입니다. `reset`에서 `s.place("ball", 위치, velocity=속도)`로 물체를 던집니다.
- **성공률 보기**: `metrics(self, s)`가 `{"hit": ...}`를 돌려주면 학습 중과 `bb.evaluate`에 표시됩니다. `bb.evaluate(task, "random")`으로 무작위 동작과 비교하세요.
- **성공과 실패 구분**: `succeeded(self, s)`는 성공으로, `terminated(self, s)`는 실패로 에피소드를 끝냅니다. 평가에 `success_rate`가 나옵니다.
- **충돌 속도**: `s.impact("ship", "pad")`는 부딪히기 직전 속도(m/s)입니다.
- **이어서 학습**: `bb.train(Balance, resume=run)` 또는 `resume="runs/Balance"`. 두 번째 학습부터는 `runs/Balance-2`처럼 새 폴더에 저장되고, 폴더는 `run.path`로 알 수 있습니다. `dir="runs/이름"`으로 정할 수도 있으며, 그 폴더에 있던 결과는 이름을 바꿔 남겨 둡니다. 정책은 첫 반복 뒤, 30초마다, 그리고 끝날 때 저장하며 Ctrl-C나 `kill`로 끝내도 저장합니다.
- **시간을 정해 학습**: `bb.train(Balance, minutes=5)`. 반복 수로 정하려면 `iterations=300`.
- **저장한 결과 불러오기**: 다른 프로그램에서도 `bb.evaluate(Balance, "runs/Balance")`처럼 폴더 이름을 줍니다. 신경망만 쓰려면 `bb.Policy("runs/Balance")(obs)`입니다.
- **URDF 로봇**: 모터는 직접 붙입니다. `robot.efforts.items()`마다 `robot.motor(joint, force=effort)`를 부르세요. 마찰은 `load_urdf(..., friction=1.2)`이나 링크 이름별 dict로 정합니다. `robot.speeds`의 속도 한계는 적용되지 않습니다.
- **녹화 화면**: `run.record("a.mp4", width=1280, height=720, yaw=0, pitch=.5, distance=4)`. 2D로만 움직이는 세계는 옆에서 보여 줍니다.
- **목표를 피한다면**: 매 스텝 보상을 주면서 목표 도달 때 에피소드를 끝내면 버티는 쪽이 이득입니다. 마지막 보상을 남은 스텝의 보상보다 크게 하세요.
- **이미 만든 Gymnasium 환경**: `run = bb.train(gym.make("CartPole-v1"))`처럼 바로 학습합니다. `bb.evaluate`, `bb.check`,
  환경의 창을 여는 `bb.show(run)`에도 그대로 넣습니다. 복사할 수 없는 환경이면 환경을 만드는 함수를 넣고, 같은 스텝에서 다시 시작하는
  `VectorEnv`도 됩니다. 관측은 한 줄로 펴고(이미지용 합성곱은 없습니다), 행동은 -1~1을 원래 범위로 바꿉니다. 직접 쓴 반복문에서는
  `act = bb.actor(env, run)`이 같은 일을 합니다: `env.step(act(obs))`. `live`와 `record`는
  bourbon 세계에서만 됩니다.
- **다른 학습 라이브러리**: `bb.to_gym(Balance)`는 Gymnasium 환경, `bb.to_gym(Balance, 64)`는 벡터 환경입니다.
- **물리만 쓰기**: `sim = bb.Sim(world, 4096)`을 만들고 `sim.step(ctrl, substeps=5)`로 진행합니다. `ctrl`의 모양은 (4096, 모터 수)입니다. 상태는 `sim.read("q")`, `"v"`, `"position"`, `"contact"`로 읽고 `sim.write(mask, q, v)`로 씁니다.
- **물리가 필요 없는 환경**: `bb.Learner(obs_dim, choices=(3,))` 또는 `bb.Learner(obs_dim, act_dim)`로 PPO만 쓸 수 있습니다.

예제마다 씨앗을 바꿔 세 번 학습했습니다(`sumo.py`는 13번). 범위는 그 전부를 담은 것이고, 값이 하나면 매번 그랬다는 뜻입니다.

| 예제 | 내용 | 학습 결과 |
|---|---|---|
| [jump_2d.py](examples/jump_2d.py) | 버튼으로 달리고 뛰는 2D 게임 | 평가 100회 중 추락 0회 |
| [pong.py](examples/pong.py) | 버튼으로 하는 퐁, 양쪽이 서로 다른 정책 | 무작위 상대에게 양쪽 모두 100판 중 100승 |
| [throw.py](examples/throw.py) | 날아오는 공을 치는 로봇 팔 | 공 100개 중 100개 (무작위 동작은 11개) |
| [lander.py](examples/lander.py) | 엔진 세 개를 켜고 끄며 착륙하기 | 100번 중 100번 부드럽게 착륙 (무작위 동작은 0번) |
| [crawler.py](examples/crawler.py) | URDF 로봇이 울퉁불퉁한 땅을 기어가기, 저장한 학습 이어 하기 | 10초에 0.8~1.2 m, 이어서 학습한 뒤 1.8~3.1 m |
| [hound.py](examples/hound.py) | MJCF 파일로 불러온 네발 로봇이 달리기 | 100번 중 0번 넘어짐, 10초에 30~35 m (무작위 동작은 99번 넘어짐) |
| [ferry_2d.py](examples/ferry_2d.py) | 움직이는 배와 승강기를 타고 꼭대기로 가는 2D 게임 | 100판 중 85~94판 도착 (무작위 동작은 0판) |
| [sumo.py](examples/sumo.py) | 두 선수가 링 밖으로 밀어내기 | 무작위 상대에게 승부의 92~100 % 승리, 13번 중 11번은 전승 |
| [tag.py](examples/tag.py) | 술래 1명과 도망자 2명, 역할별 신경망 | 아래 표 |
| [car.py](examples/car.py) | 앞바퀴로 조향해 목표까지 운전 | 200회 중 99~100% 도착 |
| [hopper_2d.py](examples/hopper_2d.py) | 한 발로 뛰는 2D 몸체 | 평가 100회 중 넘어짐 0회 |

`tag.py`에서 한 판에 잡힌 도망자 수(2명 중 평균, 200판):

| | 학습한 도망자 | 무작위 도망자 |
|---|---|---|
| **학습한 술래** | 0.6~1.2 | 1.7~2.0 |
| **무작위 술래** | 0.0 | 0.29 |

## 서버에서 학습하는 모습 보기

```sh
bourbon train biped --live 8080
```

서버는 자세 데이터만 보내고 3D 화면은 보는 사람의 브라우저가 그립니다. 아무도 보지 않으면 클립을 만들지 않습니다.
기본값은 그 컴퓨터에서만 접속할 수 있습니다. 원격 서버라면 SSH 터널을 쓰세요.

```sh
ssh -L 8080:localhost:8080 내서버      # 그다음 http://localhost:8080
```

`--live 0.0.0.0:8080`은 네트워크에 공개합니다. 로그인 기능과 암호화가 없으니 믿을 수 있는 망에서만 쓰세요.

파일로 남기는 녹화는 기본으로 꺼져 있습니다.

| 옵션 | 뜻 |
|---|---|
| `--record replay` | 3D 리플레이 HTML. 8~10초에 약 0.05~0.5 MB |
| `--record video` | MP4 (H.264). 10초에 약 0.2~0.7 MB. CPU로 그리므로 느립니다 |
| `--record both` | 둘 다 |
| `--record-every N` | N번 반복마다 하나 |
| `--keep N` | 최근 N개만 보관 |

녹화하지 않았어도 저장된 정책으로 나중에 만들 수 있습니다: `bourbon record biped runs/biped --out walk.mp4`

## 기본 과제

`cartpole`, `arm`, `drone`, `quadruped`, `quadruped-rough`, `biped`, `biped-rough`

## C와 C++

`cargo build --release` 후 [bourbon.h](crates/capi/include/bourbon.h)(C) 또는 [bourbon.hpp](crates/capi/include/bourbon.hpp)(C++17)를 포함하고 `libbourbon_core`를 링크합니다.

```sh
clang++ -std=c++17 examples/train.cpp -Icrates/capi/include \
    -Ltarget/release -lbourbon_core -Wl,-rpath,$PWD/target/release -o train
```

C 함수를 부를 수 있는 언어라면 같은 라이브러리를 쓸 수 있습니다.

학습한 정책은 `run.policy.export("walk.onnx")`나 `bourbon export runs/biped --out walk.onnx`로 ONNX 파일로 내보내
게임 엔진, 브라우저, 로봇에서 쓸 수 있습니다. 관측 정규화까지 들어 있어 `obs`를 넣으면 `action`이 나옵니다.

## Rust 명령줄 도구

`cargo run --release -- list | train | view | replay | video | eval | bench`. `view`는 GPU 창을 엽니다.

## 속도와 크기

Apple M1에서 장면마다 256개를 동시에 계산한 초당 물리 스텝입니다(시간 간격 4 ms).

| | bourbon, 스레드 1개 | MuJoCo 4.2.0, 1개 | bourbon, 8개 | MuJoCo, 8개 |
|---|---|---|---|---|
| 관절 7개 로봇 팔 | **1,960,000** | 497,000 | **5,900,000** | 2,555,000 |
| 땅 위의 네 발 로봇 | **264,000** | 137,000 | **1,108,000** | 648,000 |
| 상자 5개 탑 | **203,000** | 147,000 | **830,000** | 702,000 |

설치 크기는 numpy를 빼고 7.4 MB(GPU 부분을 빼면 2.7 MB, x86에서는 4 MB 더, MuJoCo 43.5 MB), 시작부터 첫 스텝까지는 0.03초(MuJoCo 0.06초)입니다.
x86용 휠에는 빌드가 두 벌 있어서, AVX2를 쓸 수 있는 컴퓨터에서는 그쪽을 불러옵니다. Intel Xeon 8573C의 스레드 1개로 위 표의 세 장면은 2,403,000, 245,000, 188,000스텝이고 MuJoCo는 413,000, 114,000, 125,000스텝입니다.

다른 장면에서 bourbon이 몇 배 빠른지 스레드 1개, 16개 동시로 잰 값입니다. 물체 더미는 질량 0.2~5 kg의 무작위 모형 12개씩이고, 괄호는 모형에 대한 95 % 구간입니다.

| | MuJoCo, 타원 마찰 | MuJoCo, 피라미드 마찰(기본값) |
|---|---|---|
| 몸끼리 부딪힐 수 있는 [hound.py](examples/hound.py) 로봇, 무작위 명령 | 2.0배 | 1.8배 |
| 상자 3~10개를 쌓은 탑 | 1.29배 (1.23~1.36) | 1.40배 (1.33~1.48) |
| 바닥에 놓인 상자, 공, 캡슐 8개 | 1.06배 (1.02~1.09) | 1.06배 (1.03~1.10) |
| 네 벽 사이의 16개 | 1.06배 (1.03~1.10) | 0.98배 (0.94~1.02) |

직접 재려면 `PYTHONPATH=python python benchmarks/speed.py --mujoco`와 `benchmarks/piles.py`를 실행하세요.

Apple 칩이 든 Mac에서는 macOS의 라이브러리를 통해 칩의 행렬 장치로 학습합니다. M1에서 물리까지 포함한 학습 전체의 초당 반복 수입니다.

| | 직접 만든 벡터 코드만 | 행렬 장치 사용 | |
|---|---|---|---|
| cartpole | 99 | 126 | 1.27배 |
| arm | 24.7 | 33.1 | 1.34배 |
| quadruped | 3.55 | 5.43 | 1.46배 |
| biped-rough | 2.26 | 3.11 | 1.39배 |

환경 변수 `BOURBON_OWN_PRODUCTS=1`로 끌 수 있습니다. 시드가 같으면 매번 같은 정책이 나오지만, 켰을 때와 껐을 때의 정책은 서로 다릅니다.

### GPU에서 돌리기

```python
bb.train(Walk, num_envs=8192, device="gpu")     # make, evaluate, to_gym, bb.Sim에서도 됩니다
```

물리 계산과 학습을 모두 GPU에서 합니다.
어떤 칩을 어떻게 쓰는지는 `bb.gpu_name()`이 알려줍니다. 칩이 없으면 `bb.Error`가 납니다.

| 칩 | 실행 방식 |
|---|---|
| Apple | Metal |
| NVIDIA | `pip install "bourbon-rl[cuda]"`나 CUDA 툴킷이 있으면 CUDA, 없으면 Vulkan |
| AMD, Intel | Vulkan (Windows도). 0.1.7까지 쓰던 Direct3D 12는 새 프로그램에서 틀린 값을 내서 뺐습니다 |

같은 M1에서 16,384개를 동시에 1,000스텝 계산한 초당 물리 스텝이고, 두 번 잰 것 가운데 나은 값입니다(`benchmarks/speed.py --gpu`). 예전 표는 칩이 느려지기 전에 끝나는 짧은 계산으로 재서, 로봇 팔이 3,000만까지 나왔습니다. 칩의 클럭이 낮게 머무는 때에는 로봇 팔이 800만에 그칩니다.

| | CPU 스레드 8개 | M1 GPU | |
|---|---|---|---|
| 관절 7개 로봇 팔 | 6,627,000 | **12,639,000** | 1.9배 |
| 땅 위의 네 발 로봇 | 1,019,000 | **2,203,000** | 2.2배 |
| 상자 5개 탑 | 675,000 | **1,464,000** | 2.2배 |

Kaggle의 NVIDIA Tesla T4에서 [hound.py](examples/hound.py) 로봇이 시작 자세로 서 있을 때입니다(0.1.4 버전).

| 동시에 계산한 수 | CPU 스레드 4개 | T4 (CUDA) | |
|---|---|---|---|
| 1,024 | 84,000 | **1,587,000** | 19배 |
| 16,384 | 83,000 | **3,627,000** | 44배 |

M1에서 [hound.py](examples/hound.py)의 학습 반복 한 번에 걸린 초입니다(128 x 128 신경망).

| 환경 수 | 전부 CPU | 학습만 GPU | 전부 GPU |
|---|---|---|---|
| 1,024 | **0.47** | 0.60 | 1.39 |
| 4,096 | **1.92** | 2.28 | 2.56 |
| 8,192 | **4.06** | 4.76 | 4.44 |

- 이 Mac에서는 기본값인 CPU만 쓰는 학습이 가장 빠릅니다. GPU는 T4 컴퓨터처럼 CPU가 GPU보다 많이 느린 곳에 맞습니다. 다만 거기서는 물리만 재 봤습니다. `bb.train(bb.make(Walk, 1024), device="gpu")`는 물리를 CPU에 둡니다.
- 과제 코드(`observe`, `reward` 등)는 CPU에서 돕니다.
- 단정밀도로 계산하고, 강한 충돌은 CPU보다 적은 반복으로 풉니다. 빠른 물체가 얇은 벽을 뚫지는 않지만, 맞고 나서 빠르게 도는 물체는 CPU보다 깊이 겹칩니다. 한 걸음의 반복은 기본 10번이고, 물체가 서로 쌓인 곳에서는 40번까지, 가벼운 물체가 수백 배 무거운 물체를 받치면 160번까지 늘어납니다. 상자 여덟 개짜리 탑은 서 있습니다. 더 높으면 `solver_iterations`를 올리세요. M1에서는 상자 48개짜리 더미도 돌아갑니다. 칩이 허용하는 메모리를 넘으면 오류로 알려 줍니다. 큰 더미는 GPU에 잘 맞지 않습니다. M1에서 상자 12개 더미를 512벌 돌리면 CPU가 다섯 배 빠르고, 32개 더미는 4,096벌이 되어야 비슷해집니다. 학습은 CPU와 같은 단계를 밟습니다. 다만 PPO가 표본을 경계에서 딱 잘라내므로, 반올림만 달라도 정책이 몇 퍼센트 달라질 수 있습니다.
- `@bourbon.task`의 기능은 `integrator="rk4"`만 빼고 모두 됩니다. 내장 과제는 CPU에서만 돕니다.
- **Apple M1과, CUDA로 NVIDIA Tesla T4에서 시험했습니다.** T4에서는 전체 시험이 아니라 [Kaggle 노트북](https://www.kaggle.com/code/cocoyachi/bourbon-rl-build-train-and-test-a-simulator)의 확인 항목만 돌렸습니다. Vulkan은 Linux와 Windows에서 CPU로 GPU를 흉내 내는 드라이버로 시험을 통과했고, 실제 칩에서는 돌려보지 않았습니다. 다른 GPU 시뮬레이터와도 아직 비교하지 않았습니다.

## 물리

- 일반화 좌표 관절체 동역학, 마찰 원뿔 접촉, 관절 한계, 높이맵 지형. 배정밀도로 계산합니다.
- 적분기: `semi-implicit`(기본, 빠르고 강한 서보에 안정적), `rk4`(정확도 우선).
- 접촉이 없는 3링크 진자를 RK4로 2초 계산한 결과는 MuJoCo 4.2.0과 최대 1.2e-14 rad 차이입니다.
- 접촉은 이론값과 비교했습니다. 시간 간격 4 ms의 오차입니다.

| 장면 | bourbon | bourbon rk4 | MuJoCo 기본 설정 |
|---|---|---|---|
| 비탈을 미끄러진 거리 | 0.2% | 1e-11% | 0.2% |
| 비탈에 멈춘 상자가 10초간 밀린 거리 | 0 mm | 0 mm | 8.9 mm |
| 상자 10개 탑이 20초간 어긋난 거리 | 0.0009 mm | 0.0009 mm | 6.1 mm |
| 100 kg을 얹은 1 kg 상자의 어긋남 | 0.00000002 mm | 0.00000002 mm | 9.9 mm |
| 힘 없이 도는 상자의 10초간 에너지 변화 | 2e-11% | 2e-7% | 107% |

MuJoCo는 접촉을 일부러 부드럽게 다루므로 단단한 물체를 정답으로 삼는 이 비교에서 불리합니다.
조건, 전체 결과, 한계는 [docs/accuracy.ko.md](docs/accuracy.ko.md)에 있습니다.

## 한계

- Apple M1에서 시험했고, CI가 Windows(x86-64), Linux(x86-64, ARM), macOS에서도 시험을 돌립니다. CI에는 GPU가 없습니다.
- 같은 시드라도 CPU 종류가 다르면 학습 결과가 조금 달라집니다.
- 메시는 볼록 껍질로만 부딪힙니다. 닫힌 고리 관절, 유연체, 카메라 영상 관측은 지원하지 않습니다.
- 학습 알고리즘은 PPO 하나입니다. 한 과제에서 연속값 행동과 선택 행동을 섞을 수 없습니다.
- 여러 에이전트의 한 판은 모두 함께 끝납니다. 상대는 항상 최신 정책이며, 과거 정책과 섞어 겨루는 기능은 아직 없습니다.
- MP4는 H.264 형식입니다. 나라와 용도에 따라 특허 사용 조건이 적용될 수 있습니다. HTML 리플레이에는 해당하지 않습니다.

## 소스에서 설치

[Rust](https://rustup.rs)를 설치하고 `pip install ./python`을 실행합니다. `BOURBON_GPU=0` 환경 변수를 주면 GPU 부분을 뺍니다.

## 테스트

```sh
cargo test --release --workspace
PYTHONPATH=python python -m pytest python/tests
```

## 라이선스

[MIT](LICENSE-MIT)와 [Apache-2.0](LICENSE-APACHE) 중 원하는 쪽을 고르면 됩니다.
