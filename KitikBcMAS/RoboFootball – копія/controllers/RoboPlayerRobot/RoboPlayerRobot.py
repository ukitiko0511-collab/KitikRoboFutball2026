"""
RoboPlayer_controller — финальная версия.

Получает от супервайзера:
  role  : "striker" | "support" | "goalkeeper" | "stop"
  mode  : (только для striker) 0=APPROACH 1=ALIGN 2=KICK
  target_gps : целевая позиция [x, y]
  target_direction : куда смотреть/бить [x, y]

Поведение:
- striker: едет к target_gps. Если mode=2 (KICK) — едет на максимальной скорости
  через мяч. Если mode=0,1 — обычная навигация с разворотом.
- support: едет на target_gps, на месте разворачивается лицом к target_direction.
- goalkeeper: только Y-движение по линии ворот, X почти зафиксирован.
- stop: стоит.
"""

from controller import Robot
import json
import numpy as np

robot = Robot()
ts = int(robot.getBasicTimeStep())
name = robot.getName()
channel = int(name.replace("player", ""))

recv = robot.getDevice("receiver")
recv.enable(ts); recv.setChannel(channel)

gps = robot.getDevice("gps");     gps.enable(ts)
comp = robot.getDevice("compass"); comp.enable(ts)

lm = robot.getDevice("leftMotor")
rm = robot.getDevice("rightMotor")
lm.setPosition(float('inf'))
rm.setPosition(float('inf'))
lm.setVelocity(0.0); rm.setVelocity(0.0)

# Constants
L       = 0.081
R_WHEEL = 0.031
MAX_V   = 1.7
MAX_W   = 80.0
MAX_ACC = 64.52

K1, K2  = 0.8, 3.0
TOL_POS = 0.025
TOL_ANG = 0.10

cur_spd = np.zeros(2)

# Antistuck
STUCK_STEPS  = int(2500 / ts)
STUCK_THRESH = 0.025
stuck_cnt = 0
stuck_ref = None
stuck_recovery = 0
wall_escape = False  # True = задний ход, False = поворот на месте


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def pose():
    p = np.array(gps.getValues()[:2])
    cv = comp.getValues()
    a = np.arctan2(cv[0], cv[1])
    return p, a


def go_to(my_p, my_a, gp, gh):
    d = gp - my_p
    r = np.linalg.norm(d)
    fhe = wrap(gh - my_a)
    if r < TOL_POS and abs(fhe) < TOL_ANG:
        return 0.0, 0.0, True
    lam = np.arctan2(d[1], d[0]) if r > 1e-9 else gh
    da = wrap(my_a - lam); th = wrap(gh - lam)
    rs = max(r, 0.03)
    dr = np.arctan(-K1 * th)
    kap = -(1/rs) * (K2*(da-dr) + (1+K1/(1+(K1*th)**2))*np.sin(da))
    v_abs = min(MAX_V, np.sqrt(5.5/abs(kap))) if kap != 0 else MAX_V
    v_abs /= (1 + 0.25*abs(kap))
    return v_abs, kap*v_abs, False


def wheels(v, w):
    return np.array([(v - w*L/2)/R_WHEEL, (v + w*L/2)/R_WHEEL])


def drive(target):
    global cur_spd
    pk = np.max(np.abs(target))
    if pk > MAX_W:
        target = target * (MAX_W/pk)
    diff = target - cur_spd
    ms = MAX_ACC * ts/1000.0
    md = np.max(np.abs(diff))
    if md > ms and md > 1e-12:
        diff *= ms/md
    cur_spd += diff
    lm.setVelocity(cur_spd[0])
    rm.setVelocity(cur_spd[1])


def stop():
    drive(np.zeros(2))


# ─────────────────────────────────────────────
last_role = None
last_mode = 0

while robot.step(ts) != -1:
    latest = None
    while recv.getQueueLength() > 0:
        latest = recv.getString()
        recv.nextPacket()

    if not latest:
        stop(); continue

    try:
        cmd = json.loads(latest)
    except Exception:
        stop(); continue

    if cmd.get("channel") != channel:
        stop(); continue

    role    = cmd.get("role", "support")
    mode    = cmd.get("mode", 0)
    tgt     = np.array(cmd.get("target_gps", [0.0, 0.0])[:2], dtype=float)
    tgt_dir = np.array(cmd.get("target_direction", [0.0, 0.0])[:2], dtype=float)
    teammates = cmd.get("teammates", [])    # позиции союзников
    opponents = cmd.get("opponents", [])    # позиции соперников

    if role == "stop":
        stop()
        last_role = role
        continue

    my_p, my_a = pose()

    # ── Обход других роботов и стен (potential field) ──
    AVOID_RADIUS    = 0.22    # начало отталкивания от роботов
    AVOID_STRENGTH  = 1.2

    WALL_RADIUS     = 0.20    # начало отталкивания от стен (увеличено)
    WALL_STRENGTH   = 1.5     # сила отталкивания от стен (увеличена)

    avoid_vec = np.array([0.0, 0.0])

    # Отталкивание от других роботов
    for other in teammates + opponents:
        ox, oy = other[0], other[1]
        dx, dy = my_p[0] - ox, my_p[1] - oy
        d = np.hypot(dx, dy)
        if 1e-6 < d < AVOID_RADIUS:
            factor = AVOID_STRENGTH * (1.0 - d/AVOID_RADIUS) ** 2
            avoid_vec[0] += (dx/d) * factor
            avoid_vec[1] += (dy/d) * factor

    # Отталкивание от стен (поле: x ∈ [-1.1, 1.1], y ∈ [-0.9, 0.9])
    HW_F, HH_F = 1.10, 0.90
    # Правая стенка
    d_right = HW_F - my_p[0]
    if d_right < WALL_RADIUS:
        factor = WALL_STRENGTH * (1.0 - d_right/WALL_RADIUS) ** 2
        avoid_vec[0] -= factor
    # Левая стенка
    d_left = my_p[0] - (-HW_F)
    if d_left < WALL_RADIUS:
        factor = WALL_STRENGTH * (1.0 - d_left/WALL_RADIUS) ** 2
        avoid_vec[0] += factor
    # Верхняя стенка
    d_top = HH_F - my_p[1]
    if d_top < WALL_RADIUS:
        factor = WALL_STRENGTH * (1.0 - d_top/WALL_RADIUS) ** 2
        avoid_vec[1] -= factor
    # Нижняя стенка
    d_bot = my_p[1] - (-HH_F)
    if d_bot < WALL_RADIUS:
        factor = WALL_STRENGTH * (1.0 - d_bot/WALL_RADIUS) ** 2
        avoid_vec[1] += factor

    # Флаг — робот прижат к стене
    near_wall = (d_right < 0.08 or d_left < 0.08 or
                 d_top < 0.08 or d_bot < 0.08)

    if np.linalg.norm(avoid_vec) > 1e-6:
        tgt_avoided = tgt + avoid_vec
    else:
        tgt_avoided = tgt

    # Antistuck recovery — продолжаем разворот если в режиме восстановления
    if stuck_recovery > 0:
        stuck_recovery -= 1
        if wall_escape:
            # Едем назад с лёгким поворотом
            drive(np.array([-25.0, -22.0]))
        else:
            # Поворот на месте
            drive(np.array([-30.0, 30.0]))
        continue

    if stuck_ref is None:
        stuck_ref = my_p.copy()
    stuck_cnt += 1
    if stuck_cnt >= STUCK_STEPS:
        moved = np.linalg.norm(my_p - stuck_ref)
        if moved < STUCK_THRESH:
            # Робот не двигался — анализируем причину
            trying_to_move = np.max(np.abs(cur_spd)) > 1.0
            # Цель далеко = робот должен куда-то ехать но не может
            target_far = np.linalg.norm(tgt - my_p) > 0.10
            
            if near_wall and target_far:
                # Прижат к стене и нужно ехать — задний ход
                stuck_recovery = int(500 / ts)
                wall_escape = True
            elif role == "striker":
                ball_close = np.linalg.norm(tgt - my_p) < 0.25
                if ball_close and trying_to_move:
                    stuck_recovery = int(400 / ts)
                    wall_escape = False
            elif role == "goalkeeper":
                ball_close = np.linalg.norm(np.array([tgt_dir[0], tgt_dir[1]]) - my_p) < 0.20
                if ball_close and trying_to_move:
                    stuck_recovery = int(400 / ts)
                    wall_escape = False
            
            stuck_cnt = 0
            stuck_ref = my_p.copy()
            if stuck_recovery > 0:
                continue
        else:
            stuck_cnt = 0
            stuck_ref = my_p.copy()

    # Reset state machine on role change
    if role != last_role:
        last_role = role

    # ── ROLE BEHAVIOR ──
    if role == "striker":
        gx, gy   = tgt_dir[0], tgt_dir[1]
        ball_x   = tgt[0] if mode in (0, 1) else tgt[0]  # tgt = kick_pt or align_pt
        # Направление к воротам (цель удара)
        gh_to_goal = np.arctan2(gy - my_p[1], gx - my_p[0])

        if mode == 2:  # KICK — полная скорость прямо через мяч
            v, w, _ = go_to(my_p, my_a, tgt, gh_to_goal)
            v = max(v * 1.4, 0.6)   # форсаж

        elif mode == 1:  # ALIGN — подъезжаем с выравниванием к воротам
            v, w, reached = go_to(my_p, my_a, tgt, gh_to_goal)
            if reached:
                ae = wrap(gh_to_goal - my_a)
                if abs(ae) > 0.05:
                    v, w = 0.0, np.clip(ae * 5.0, -6.0, 6.0)
                else:
                    v, w = 0.5, 0.0   # ползём к мячу

        else:  # mode == 0: APPROACH — едем к kick_pt с обходом союзников
            # Используем tgt_avoided (с отталкиванием от других роботов)
            target = tgt_avoided
            head = np.arctan2(target[1] - my_p[1], target[0] - my_p[0])
            dist_to_tgt = np.linalg.norm(tgt - my_p)  # дистанция к ОРИГИНАЛЬНОЙ цели

            if dist_to_tgt < 0.04:
                # kick_pt достигнут — двигаемся прямо к мячу
                v, w = 0.6, 0.0
                ae = wrap(gh_to_goal - my_a)
                if abs(ae) > 0.15:
                    w = np.clip(ae * 4.0, -5.0, 5.0)
                    v = 0.3
            else:
                v, w, _ = go_to(my_p, my_a, target, head)
                # Минимальная скорость чтобы не застрять
                if abs(v) < 0.15:
                    v = 0.3
                    w = np.clip(wrap(head - my_a) * 4.0, -5.0, 5.0)

    elif role == "goalkeeper":
        # Goalkeeper не обходит — у него узкая зона
        gh = np.arctan2(tgt_dir[1]-my_p[1], tgt_dir[0]-my_p[0])
        v, w, reached = go_to(my_p, my_a, tgt, gh)
        if reached:
            ae = wrap(gh - my_a)
            if abs(ae) > 0.08:
                v, w = 0.0, np.clip(ae * 4.0, -5.0, 5.0)
            else:
                stop(); continue

    elif role == "support":
        # Support обходит союзников
        target = tgt_avoided
        gh = np.arctan2(tgt_dir[1]-my_p[1], tgt_dir[0]-my_p[0])
        v, w, reached = go_to(my_p, my_a, target, gh)
        # reached проверяем по оригинальной цели
        if np.linalg.norm(tgt - my_p) < TOL_POS:
            ae = wrap(gh - my_a)
            if abs(ae) > 0.10:
                v, w = 0.0, np.clip(ae * 3.5, -5.0, 5.0)
            else:
                stop(); continue
    else:
        stop(); continue

    drive(wheels(v, w))