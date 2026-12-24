# 접촉 정확도 비교

교과서 공식으로 정답을 알 수 있는 장면 여섯 개를 이 시뮬레이터와 MuJoCo 4.2.0에서 똑같이 계산했습니다.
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
- 물체가 많은 장면의 속도는 MuJoCo 기본 설정이 더 빠릅니다. 상자 10개 탑에서 약 2배입니다.
- 관절 로봇이 땅과 부딪치는 장면은 정답 공식이 없어 넣지 않았습니다. 이 표가 그런 장면의 정확도를 보장하지는 않습니다.

## 결과

```
slide: A box slides 2 s down a 20 degree slope, friction 0.2: relative error of the distance.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                        5.00e-04     1.00e-03     2.00e-03     4.00e-03
bourbon rk4                    7.97e-13     3.22e-12     1.27e-11     5.06e-11
MuJoCo default               5.10e-04     1.03e-03     2.09e-03     4.48e-03
MuJoCo strict friction       5.54e-04     1.02e-03     2.17e-03     4.27e-03

stick: The same slope with friction 0.8 for 10 s: the box must not move (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                        4.60e-14     1.84e-13     7.34e-13     2.92e-12
bourbon rk4                    6.44e-15     2.58e-14     1.05e-13     4.43e-13
MuJoCo default               8.80e-03     8.83e-03     8.89e-03     9.01e-03
MuJoCo strict friction       7.00e-05     1.02e-04     1.66e-04     2.93e-04

roll: A ball rolls 2 s down the slope without slipping: relative error of the distance.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                        5.00e-04     1.00e-03     2.00e-03     4.00e-03
bourbon rk4                    9.82e-15     2.78e-15     2.22e-15     7.41e-16
MuJoCo default               1.38e-03     1.89e-03     2.89e-03     4.90e-03
MuJoCo strict friction       1.49e-03     1.99e-03     2.99e-03     5.00e-03

skid: A ball thrown at 5 m/s skids until it rolls at 5/7 of that: relative speed error.
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                        1.39e-14     1.08e-14     6.09e-15     1.52e-14
bourbon rk4                    1.45e-14     1.39e-14     7.96e-15     1.33e-14
MuJoCo default               5.93e-04     7.19e-04     1.16e-03     1.16e-03
MuJoCo strict friction       6.19e-04     7.43e-04     1.87e-03     5.99e-03

stack: Ten 20 cm boxes stand for 20 s: largest distance from the exact position (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                        6.26e-08     4.27e-07     3.03e-07     8.73e-06
bourbon rk4                    5.02e-08     1.15e-07     7.44e-07     4.13e-06
MuJoCo default               6.10e-03     6.10e-03     6.10e-03     6.10e-03
MuJoCo strict friction       6.10e-03     6.10e-03     6.10e-03     6.10e-03

heavy: A 100 kg box stands on a 1 kg box for 5 s: largest distance from the exact position (m).
time step                        1 ms         2 ms         4 ms         8 ms
bourbon                        3.80e-10     4.64e-10     1.88e-09     7.16e-08
bourbon rk4                    1.28e-10     5.11e-10     2.07e-09     8.22e-08
MuJoCo default               9.91e-03     9.91e-03     9.91e-03     9.91e-03
MuJoCo strict friction       9.91e-03     9.91e-03     9.91e-03     9.91e-03

speed: steps per second of the ten-box stack, one thread
bourbon                           44349
bourbon rk4                       39349
MuJoCo default                  88282
MuJoCo strict friction          25513
```

## 계산 방법

- 접촉과 마찰은 투영 가우스-자이델 반복에 비선형 켤레 기울기 가속을 더해 풉니다(Silcowitz 등, 2010).
  접촉이 적으면 접촉 상태가 두 번 이어서 같을 때 연립방정식을 바로 풀고, 오차가 줄지 않으면 되돌립니다.
  물체끼리 쌓여 있으면 모든 접촉을 한꺼번에 푸는 뉴턴 단계를 섞고, 효과가 없으면 반복 계산만 씁니다.
- `rk4`는 접촉이 없을 때 4차 룽게-쿠타를 씁니다. 접촉이 있어도 충돌이 없는 구간에서는 처음과 끝 속도의 평균으로 움직여 위치가 2차로 정확합니다.
- 충돌하는 순간은 두 적분기 모두 1차입니다. 충돌이 중요하면 `dt`를 줄이세요.
