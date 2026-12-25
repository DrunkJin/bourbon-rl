# 접촉 정확도 비교

교과서 공식으로 정답을 알 수 있는 장면 일곱 개를 이 시뮬레이터와 MuJoCo 4.2.0에서 똑같이 계산했습니다.
측정 환경은 Apple M1, 스레드 1개입니다. 값은 오차이고 작을수록 정확합니다.

```sh
pip install mujoco
PYTHONPATH=python python benchmarks/accuracy.py --mujoco
```

## 읽는 법

- `bourbon`은 기본 적분기, `bourbon rk4`는 `World(integrator="rk4")`입니다.
- `MuJoCo default`는 타원 마찰 원뿔 외에는 기본 설정입니다. `strict friction`은 `impratio=10`, `noslip_iterations=10`을 더한 것입니다.
- 정답은 물체가 완전히 단단하다고 가정합니다. MuJoCo의 접촉은 설계상 조금 눌리고 조금 미끄러지는 모델이라 이 기준에서 불리합니다.
  `solref`, `solimp`를 조정하면 눌림을 줄일 수 있지만 여기서는 시험하지 않았습니다.
- 관절 로봇이 땅과 부딪치는 장면은 정답 공식이 없어 넣지 않았습니다. 이 표가 그런 장면의 정확도를 보장하지는 않습니다.

## 결과

```
slide: A box slides 2 s down a 20 degree slope, friction 0.2: relative error of the distance.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      5.00e-04     1.00e-03     2.00e-03     4.00e-03
bourbon rk4                  5.43e-13     2.14e-12     8.35e-12     3.31e-11
MuJoCo default               5.10e-04     1.03e-03     2.09e-03     4.48e-03
MuJoCo strict friction       5.54e-04     1.02e-03     2.17e-03     4.27e-03

stick: The same slope with friction 0.8 for 10 s: the box must not move (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      3.08e-13     1.23e-12     4.93e-12     1.97e-11
bourbon rk4                  3.08e-13     1.23e-12     4.93e-12     1.97e-11
MuJoCo default               8.80e-03     8.83e-03     8.89e-03     9.01e-03
MuJoCo strict friction       7.00e-05     1.02e-04     1.66e-04     2.93e-04

roll: A ball rolls 2 s down the slope without slipping: relative error of the distance.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      5.00e-04     1.00e-03     2.00e-03     4.00e-03
bourbon rk4                  1.52e-14     3.34e-15     6.49e-15     9.27e-16
MuJoCo default               1.38e-03     1.89e-03     2.89e-03     4.90e-03
MuJoCo strict friction       1.49e-03     1.99e-03     2.99e-03     5.00e-03

skid: A ball thrown at 5 m/s skids until it rolls at 5/7 of that: relative speed error.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      1.45e-14     6.71e-15     5.84e-15     2.49e-16
bourbon rk4                  1.45e-14     6.71e-15     5.84e-15     1.24e-16
MuJoCo default               5.93e-04     7.19e-04     1.16e-03     1.16e-03
MuJoCo strict friction       6.19e-04     7.43e-04     1.87e-03     5.99e-03

stack: Ten 20 cm boxes stand for 20 s: largest distance from the exact position (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      3.10e-08     1.43e-07     9.23e-07     1.06e-06
bourbon rk4                  3.09e-08     1.41e-07     8.65e-07     3.69e-05
MuJoCo default               6.10e-03     6.10e-03     6.10e-03     6.10e-03
MuJoCo strict friction       6.10e-03     6.10e-03     6.10e-03     6.10e-03

heavy: A 100 kg box stands on a 1 kg box for 5 s: largest distance from the exact position (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      7.18e-13     2.82e-12     1.88e-11     2.46e-08
bourbon rk4                  7.19e-13     2.82e-12     1.82e-11     4.28e-08
MuJoCo default               9.91e-03     9.91e-03     9.91e-03     9.91e-03
MuJoCo strict friction       9.91e-03     9.91e-03     9.91e-03     9.91e-03

tumble: A 5 x 10 x 40 cm box spins 10 s in weightless space, first at 6 rad/s: relative change of its energy.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                      4.71e-12     2.39e-12     1.18e-12     5.94e-13
bourbon rk4                  2.82e-12     7.03e-11     1.94e-09     5.69e-08
MuJoCo default               1.93e-01     4.29e-01     1.07e+00     3.57e+00
MuJoCo strict friction       1.93e-01     4.29e-01     1.07e+00     3.57e+00

speed: steps per second of the ten-box stack, one thread
bourbon                         92350
bourbon rk4                     74208
MuJoCo default                  89645
MuJoCo strict friction          25621
```

## 계산 방법

- 접촉과 마찰은 투영 가우스-자이델 반복에 비선형 켤레 기울기 가속을 더해 풉니다(Silcowitz 등, 2010).
  접촉이 적으면 접촉 상태가 두 번 이어서 같을 때 연립방정식을 바로 풀고, 오차가 줄지 않으면 되돌립니다.
  물체끼리 쌓여 있으면 모든 접촉을 한꺼번에 푸는 뉴턴 단계를 섞고, 효과가 없으면 반복 계산만 씁니다.
- 관절이 달리지 않은 자유 물체는 먼저 걸음 끝까지 아무것도 닿지 않은 것처럼 움직이고, 접촉은 그 끝 상태를 고칩니다. 힘 없이 도는 운동은
  오일러 방정식을 중점 규칙으로 풀어서 각운동량과 회전 에너지가 반올림 오차 안에서 그대로 남습니다(`tumble`). MuJoCo의 기본 적분기는
  같은 장면에서 에너지가 늘고, `integrator="implicitfast"`는 4 ms에서 10초 동안 48 %를 잃었습니다. 관절이 있는 로봇의 몸통에는 아직
  적용하지 않았습니다.
- 관절이 달리지 않은 상자와 메시가 한 걸음에 5 mm 넘게 움직이면, 접촉을 푼 뒤 도착할 자리를 다시 봅니다. 서로 0.1 mm 넘게 파고들었거나, 얇은
  판을 지나쳤거나, 가는 길에 스쳐 갔으면 거기서 찾은 접촉을 더해 다시 풀고, 가장 덜 파고든 답을 씁니다. 그 걸음에 맞아서 빨라진 물체도 봅니다.
  5 rad/s로 돌면서 2 m/s로 부딪치는 상자 쌍 가운데 1 mm 넘게 파고드는 것이 17 %에서 0.4 % 아래로 줄었습니다. 두께 2 mm인 상자 판과 메시 판은
  2-30 m/s로 바닥이나 다른 판에 부딪치는 시험(각각 800번)에서 한 번도 뚫고 지나가지 않았습니다. 지형과 관절이 있는 로봇은 이렇게 보지
  않습니다. 그래픽 칩에서도 아직 하지 않습니다.
- 관절이 달리지 않은 구와 캡슐도 한 걸음에 10 mm 넘게 가까워질 수 있으면 가는 길을 봅니다. 두께 2 cm인 벽에 30 m/s로 던지면 0.1.7에서는 공의
  41 %가 뚫고 지나갔고, 이제 3-30 m/s에서 하나도 지나가지 않습니다(4 ms). 서로 10 m/s로 날아오는 쌍 3,000개씩에서 10 mm 넘게 겹친 것은
  72-85 %에서 0 %가 되었습니다. 30 m/s에서는 캡슐끼리 0.3 %가 10 mm 넘게, 19 %가 1 mm 넘게 겹칩니다. 그 대신 둥근 물체가 많이 쌓인 장면은
  4-12 % 느려졌습니다.
- 떨어진 채 스쳐 지나가는 빠른 상자와 메시는 서로 건드리지 않습니다. 구와 캡슐, 관절이 있는 로봇은 시작할 때 10 mm 안에 있고 한 걸음 안에
  옆으로 벗어나면, 닿지 않았는데 밀릴 수 있습니다.
- 다시 풀어도 물체가 얇은 쪽 두께의 약 1/8 넘게 파고들면, 그 물체들은 처음 닿는 곳에서 그 걸음의 움직임을 멈춥니다. 속도는 그대로이고 시간만
  조금 잃습니다. 떨어지지 않은 만큼은 중력이 더한 속도를 뺍니다. 다음 걸음이 똑같이 되풀이되지 않도록 걸음의 1/16은 언제나 나아갑니다. 서로 엉킨
  막대는 여러 걸음을 잇달아 이렇게 천천히 갈 수 있습니다.
- 각각 2-12 m/s로 다가오며 축마다 60 rad/s까지 도는 물체 쌍 12,000개를 4 ms로 한 걸음 풀었습니다. 14 x 10 x 5 cm 상자, 20 x 12 x 0.4 cm 판,
  굵기 8 mm인 30 cm 막대 가운데 10 mm 넘게 겹친 쌍은 없었습니다(0.1.6에서는 28, 6, 112개). 1 mm 넘게 겹친 쌍은 135, 1, 11개입니다.
  2 ms에서는 막대 하나가 9.4 mm 겹쳤습니다.
- 가는 막대는 그래도 드물게 서로 뚫고 지나갑니다. 위의 막대 12,000쌍을 40 ms 동안 풀면 4 ms에서 27쌍이 지나가고, 2 ms와 1 ms에서는 없었습니다.
  0.1.6은 4 ms에서 6,416쌍, 2 ms에서 2,518쌍, 1 ms에서 403쌍이 지나갔습니다. 빠르게 도는 가는 물체에는 `dt`를 줄이세요.
- 다음은 아직 지나칠 수 있습니다. 관절이 있는 로봇에 붙은 얇은 판, 한 걸음에 제 두께의 천 배 넘게 나는 판(두께 0.2 mm, 40 m/s, `dt` 20 ms)입니다.
  이미 겹친 물체를 떼어 놓을 때는 각운동량이 조금 바뀝니다. 그래픽 칩은 이렇게 멈추지 않습니다.
- 접촉의 충격량은 걸음이 시작될 때의 각운동량에 더하고, 거기서부터 자유 회전을 풉니다. 그래서 구르고 부딪치는 물체도 각운동량이 남습니다.
- 접촉은 자유 회전이 끝난 뒤의 각속도로 풉니다. 다만 한 걸음에 많이 도는 물체일수록 걸음이 시작될 때의 각속도에 가깝게 쓰고, 0.1 rad 넘게 돌면
  그것만 씁니다. 그러지 않으면 맞고 나서 한 걸음에 몇 바퀴씩 도는 가는 막대가 에너지를 얻습니다(0.1.6에서는 한 걸음에 2.7배가 된 적이 있습니다).
- 한꺼번에 여러 곳에서 튀는 물체는 저마다 제 속도로 튀면 에너지가 늘 수 있습니다. 그때는 맞닿은 무리마다 에너지가 늘지 않는 만큼만 튑니다.
  좁은 틈에 끼어 튈 자리가 없으면 튀지 않습니다. 그래픽 칩도 에너지는 이렇게 막습니다(단정밀도라 한 걸음에 1e-5까지는 늘 수 있습니다).
- 빠르게 돌면서 아주 가깝게 스치는 상자와 메시는 꼭짓점마다 속도와 가속도로 다음에 닿을 수 있는 가장 이른 때를 계산해 가며 살핍니다. 걸음을 시작할
  때 0.1 mm 안에 있던 물체는 살피지 않고 닿은 것으로 칩니다. 128번 살펴도 모르면 역시 닿은 것으로 칩니다. 꼭짓점 64개짜리 메시 여덟 쌍이 한꺼번에
  스치면 M1에서 한 걸음이 약 0.5 ms 걸립니다(0.1.6은 약 2.4 ms, 0.1.5는 약 0.1 ms).
- 튐은 닿는 순간이 아니라 닿는 걸음에서 일어납니다. 그래서 한 걸음에 가는 거리만큼 일찍 튀어, 1 m에서 떨어뜨린 공(반발 0.5)은 `dt` 10 ms에서
  25 cm 대신 29 cm까지 오릅니다. 0.1.5는 대신 바닥에 15 mm 파고들었습니다. 4 ms 아래에서는 차이가 작습니다.
- `rk4`는 접촉이 없을 때 4차 룽게-쿠타를 씁니다. 접촉이 있어도 충돌이 없는 구간에서는 처음과 끝 속도의 평균으로 움직여 위치가 2차로 정확합니다.
  다만 접촉한 채 돌림힘을 받으며 여러 축으로 도는 자유 물체의 각속도는 1차입니다.
- 충돌하는 순간은 두 적분기 모두 1차입니다. 충돌이 중요하면 `dt`를 줄이세요.
