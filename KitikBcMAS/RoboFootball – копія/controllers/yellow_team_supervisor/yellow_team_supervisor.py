"""
Yellow Team Supervisor — зеркало синих.
"Cognitive Multi-agent Systems" (Hajduk, Sukop, Haun)

Жёлтые: player6..10, атакует влево (-x), защищает ворота на x = +1.1
"""

from controller import Supervisor
import json
import numpy as np

# ──────────────────────────────────────────────
# Константы поля
# ──────────────────────────────────────────────
FIELD_W      = 2.2
FIELD_H      = 1.8
OUR_GOAL_X   =  1.1     # Жёлтые ворота (справа)
OPP_GOAL_X   = -1.1     # Ворота соперника (слева)
GOAL_Y_HALF  =  0.3
GOAL_DEPTH   =  0.1
DEFENSE_ZONE_X  =  0.6
MIDFIELD_ZONE_X = -0.1
ATTACK_ZONE_X   = -0.5

TEAM = [6, 7, 8, 9, 10]

BASIC_STRATEGY = "OFFENSE"

# Пороги — зеркальные по X
S1_THRESHOLDS = {
    "TD_hi":  0.55, "TD_lo":  0.40,
    "D_hi":  -0.10, "D_lo":   0.05,
    "M_hi":  -0.50, "M_lo":  -0.35,
    "A_hi":  -0.85, "A_lo":  -0.70,
}
S2_THRESHOLDS = {
    "TD_hi":  0.80, "TD_lo":  0.65,
    "D_hi":   0.15, "D_lo":   0.30,
    "M_hi":  -0.20, "M_lo":  -0.05,
    "A_hi":  -0.60, "A_lo":  -0.45,
}

KICK_OFFSET    = 0.16
ALIGN_DIST     = 0.10
KICK_DIST      = 0.05
LOSE_BALL_DIST = 0.28
OWN_PENALTY_X  =  0.65  # x > этого → наша штрафная (жёлтые)

HW = FIELD_W / 2
HH = FIELD_H / 2


def safe(x, y):
    return [np.clip(x, -HW+0.15, HW-0.15),
            np.clip(y, -HH+0.15, HH-0.15)]


def get_target_for_role(role, ball, robots, opp_goal_x, our_goal_x):
    bx, by = ball

    if role == "goalkeeper":
        gk_x = our_goal_x - 0.15
        t_y  = np.clip(by, -GOAL_Y_HALF, GOAL_Y_HALF)
        return safe(gk_x, t_y), [opp_goal_x, 0.0]

    elif role == "defender":
        def_x = our_goal_x - 0.28
        t_y   = np.clip(by * 0.8, -GOAL_Y_HALF * 1.5, GOAL_Y_HALF * 1.5)
        return safe(def_x, t_y), [opp_goal_x, 0.0]

    elif role == "right_back":
        t_y = np.clip(by + 0.15, 0.05, FIELD_H/2 - 0.12)
        return safe(0.50, t_y), [opp_goal_x, 0.0]

    elif role == "left_back":
        t_y = np.clip(by - 0.15, -FIELD_H/2 + 0.12, -0.05)
        return safe(0.50, t_y), [opp_goal_x, 0.0]

    elif role == "back_defender":
        return safe(our_goal_x - 0.38, np.clip(by * 0.6, -0.35, 0.35)), [opp_goal_x, 0.0]

    elif role == "centre_back":
        return safe(0.32, np.clip(by * 0.5, -0.28, 0.28)), [opp_goal_x, 0.0]

    elif role == "def_midfielder":
        return safe(DEFENSE_ZONE_X - 0.12, np.clip(by, -0.45, 0.45)), [opp_goal_x, 0.0]

    elif role == "midfielder":
        return safe(0.0, np.clip(by * 0.7, -0.45, 0.45)), [opp_goal_x, 0.0]

    elif role == "centre_forward":
        return safe(opp_goal_x + 0.32, np.clip(by * 0.3, -0.18, 0.18)), [opp_goal_x, 0.0]

    elif role == "right_forward":
        return safe(opp_goal_x + 0.28, np.clip(GOAL_Y_HALF + 0.05, 0.10, FIELD_H/2 - 0.12)), [opp_goal_x, 0.10]

    elif role == "left_forward":
        return safe(opp_goal_x + 0.28, np.clip(-GOAL_Y_HALF - 0.05, -FIELD_H/2 + 0.12, -0.10)), [opp_goal_x, -0.10]

    elif role == "striker":
        return safe(bx, by), [opp_goal_x, 0.0]

    else:
        return [0.0, 0.0], [opp_goal_x, 0.0]


def striker_target(my_pos, ball, mode):
    bx, by = ball
    mx, my = my_pos

    in_own_penalty = bx > OWN_PENALTY_X
    if in_own_penalty:
        side   = 1.0 if by >= 0 else -1.0
        goal_x = -0.3
        goal_y = side * 0.7
        gdx = goal_x - bx; gdy = goal_y - by
        glen = np.hypot(gdx, gdy)
        if glen > 1e-6: gdx, gdy = gdx/glen, gdy/glen
        else:           gdx, gdy = -1.0, 0.0
        kpx = np.clip(bx + gdy*0.15*side, -HW+0.15, HW-0.15)
        kpy = np.clip(by - gdx*0.15*side, -HH+0.15, HH-0.15)
    else:
        goal_x, goal_y = OPP_GOAL_X, 0.0
        gdx = goal_x - bx; gdy = goal_y - by
        glen = np.hypot(gdx, gdy)
        if glen > 1e-6: gdx, gdy = gdx/glen, gdy/glen
        else:           gdx, gdy = -1.0, 0.0
        kpx_raw = bx - gdx*KICK_OFFSET
        kpy_raw = by - gdy*KICK_OFFSET
        if abs(kpy_raw) > HH - 0.15 or abs(kpx_raw) > HW - 0.15:
            side = 1.0 if by < 0 else -1.0
            kpx = np.clip(bx - gdx*0.10, -HW+0.15, HW-0.15)
            kpy = np.clip(by + side*0.18, -HH+0.15, HH-0.15)
        else:
            kpx = np.clip(kpx_raw, -HW+0.15, HW-0.15)
            kpy = np.clip(kpy_raw, -HH+0.15, HH-0.15)

    rel_x    = mx - bx; rel_y = my - by
    along    = rel_x*gdx + rel_y*gdy
    perp     = rel_x*gdy - rel_y*gdx
    perp_abs = abs(perp)
    dist     = np.hypot(rel_x, rel_y)

    if along > 0.05 and dist < 0.18:
        side2 = 1.0 if perp > 0 else -1.0
        bpx = np.clip(bx + side2*gdy*0.18 - gdx*0.12, -HW+0.15, HW-0.15)
        bpy = np.clip(by - side2*gdx*0.18 - gdy*0.12, -HH+0.15, HH-0.15)
        return bpx, bpy, goal_x, goal_y, 0

    if mode == 0:
        condition_behind = along < -0.02 and perp_abs < 0.09 and dist < ALIGN_DIST + 0.06
        condition_close  = dist < 0.07 and perp_abs < 0.10
        if condition_behind or condition_close:
            mode = 1
        return kpx, kpy, goal_x, goal_y, mode
    elif mode == 1:
        if along > 0.02 or perp_abs > 0.12 or dist > LOSE_BALL_DIST:
            return kpx, kpy, goal_x, goal_y, 0
        if dist < KICK_DIST + 0.07 and perp_abs < 0.07:
            mode = 2
        ax = np.clip(bx - gdx*KICK_OFFSET*0.5, -HW+0.15, HW-0.15)
        ay = np.clip(by - gdy*KICK_OFFSET*0.5, -HH+0.15, HH-0.15)
        return ax, ay, goal_x, goal_y, mode
    else:
        if dist > LOSE_BALL_DIST:
            return kpx, kpy, goal_x, goal_y, 0
        px = np.clip(bx + gdx*0.12, -HW+0.15, HW-0.15)
        py = np.clip(by + gdy*0.12, -HH+0.15, HH-0.15)
        return px, py, goal_x, goal_y, mode


class MasterAgent:
    def __init__(self, strategy="OFFENSE"):
        self.strategy    = strategy
        self.action      = "defense"
        self.prev_action = "defense"

    def select_action(self, ball_pos, ball_speed, our_robots, opp_robots):
        bx  = ball_pos[0]
        thr = S1_THRESHOLDS if self.strategy == "DEFENSE" else S2_THRESHOLDS
        a   = self.action
        # Для жёлтых мяч летит к нам если vx > 0
        ball_toward_us = (ball_speed[0] > 0.05)

        if a == "total_defense":
            if bx < thr["TD_hi"]:
                a = "defense"
        elif a == "defense":
            if bx > thr["TD_lo"] or ball_toward_us:
                a = "total_defense"
            elif bx < thr["D_hi"]:
                a = "midfield"
        elif a == "midfield":
            if bx > thr["D_lo"]:
                a = "defense"
            elif bx < thr["M_hi"]:
                a = "attack"
        elif a == "attack":
            if bx > thr["M_lo"]:
                a = "midfield"
            elif bx < thr["A_hi"]:
                a = "total_attack"
        elif a == "total_attack":
            if bx > thr["A_lo"]:
                a = "attack"

        self.action = a
        return a

    def assign_roles(self, action, our_robots_sorted_by_x):
        # Для жёлтых сортировка обратная: самый ПРАВЫЙ = goalkeeper
        ids = [r[0] for r in our_robots_sorted_by_x]
        if self.strategy == "DEFENSE":
            return self._assign_s1(action, ids)
        else:
            return self._assign_s2(action, ids)

    def _assign_s1(self, action, ids):
        """ids[4] = самый правый = goalkeeper"""
        roles = {}
        if action == "total_defense":
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "right_back"
            roles[ids[1]] = "left_back"
            roles[ids[0]] = "def_midfielder"
        elif action in ("defense", "midfield"):
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "right_back"
            roles[ids[1]] = "left_back"
            roles[ids[0]] = "striker"
        elif action in ("attack", "total_attack"):
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "midfielder"
            roles[ids[1]] = "centre_forward"
            roles[ids[0]] = "striker"
        return roles

    def _assign_s2(self, action, ids):
        """ids[4] = самый правый = goalkeeper"""
        roles = {}
        if action == "total_defense":
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "back_defender"
            roles[ids[1]] = "centre_back"
            roles[ids[0]] = "def_midfielder"
        elif action == "defense":
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "back_defender"
            roles[ids[1]] = "centre_back"
            roles[ids[0]] = "striker"
        elif action == "midfield":
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "back_defender"
            roles[ids[1]] = "midfielder"
            roles[ids[0]] = "striker"
        elif action == "attack":
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "defender"
            roles[ids[2]] = "right_forward"
            roles[ids[1]] = "left_forward"
            roles[ids[0]] = "striker"
        elif action == "total_attack":
            roles[ids[4]] = "goalkeeper"
            roles[ids[3]] = "midfielder"
            roles[ids[2]] = "right_forward"
            roles[ids[1]] = "left_forward"
            roles[ids[0]] = "striker"
        return roles

    def override_closest_to_ball(self, roles, sorted_robots, ball_pos):
        ball = np.array(ball_pos[:2])
        striker_ch   = None
        striker_dist = float('inf')
        for ch, role in roles.items():
            if role == "striker":
                striker_ch = ch
                pos = next((np.array([x, y]) for c, x, y in sorted_robots if c == ch), None)
                if pos is not None:
                    striker_dist = np.linalg.norm(ball - pos)
                break
        if striker_dist > 0.5:
            min_dist   = striker_dist
            closest_ch = striker_ch
            for ch, role in roles.items():
                if role in ("goalkeeper", "striker"):
                    continue
                pos = next((np.array([x, y]) for c, x, y in sorted_robots if c == ch), None)
                if pos is not None:
                    d = np.linalg.norm(ball - pos)
                    if d < min_dist:
                        min_dist   = d
                        closest_ch = ch
            if closest_ch != striker_ch and closest_ch is not None:
                old_role = roles[closest_ch]
                roles[closest_ch] = "striker"
                if striker_ch is not None:
                    roles[striker_ch] = old_role
        return roles


# ──────────────────────────────────────────────
# Старты и ресет
# ──────────────────────────────────────────────
BLUE_START = {
    1: [-0.9,  0.0,  0.025], 2: [-0.6,  0.3,  0.025],
    3: [-0.6, -0.3,  0.025], 4: [-0.3,  0.2,  0.025],
    5: [-0.3, -0.2,  0.025],
}
YELLOW_START = {
    6:  [ 0.9,  0.0,  0.025], 7:  [ 0.6,  0.3,  0.025],
    8:  [ 0.6, -0.3,  0.025], 9:  [ 0.3,  0.2,  0.025],
    10: [ 0.3, -0.2,  0.025],
}
BALL_START   = [0.0, 0.0, 0.0215]
GOAL_X_RIGHT =  1.09
GOAL_X_LEFT  = -1.09


# ──────────────────────────────────────────────
# Детекция гола / аута (только для остановки своих)
# ──────────────────────────────────────────────
GOAL_X_RIGHT_THR =  1.05
GOAL_X_LEFT_THR  = -1.05

def goal_or_out(ball):
    """Возвращает True если мяч в зоне гола или аута — останавливаемся."""
    bx, by = ball
    if bx >= GOAL_X_RIGHT_THR or bx <= GOAL_X_LEFT_THR:
        return True
    if abs(by) > HH:
        return True
    return False


def reset_all(ball_node, all_nodes):
    ball_node.getField("translation").setSFVec3f(BALL_START)
    ball_node.resetPhysics()
    for ch, p in {**BLUE_START, **YELLOW_START}.items():
        n = all_nodes.get(ch)
        if n is None: continue
        try:
            n.getField("translation").setSFVec3f(p)
            rf = n.getField("rotation")
            if rf: rf.setSFRotation([0.0, 0.0, 1.0, 0.0])
            n.resetPhysics()
        except Exception as e:
            print(f"[reset] player{ch}: {e}")


# ──────────────────────────────────────────────
# Главная программа
# ──────────────────────────────────────────────
supervisor = Supervisor()
timestep   = int(supervisor.getBasicTimeStep())
emitter    = supervisor.getDevice("emitter")

ball_node   = supervisor.getFromDef("Ball")
robot_nodes = {i: supervisor.getFromDef(f"player{i}") for i in TEAM}
OPP_TEAM    = [1, 2, 3, 4, 5]
opp_nodes   = {i: supervisor.getFromDef(f"player{i}") for i in OPP_TEAM}
all_nodes   = {**robot_nodes, **opp_nodes}

master = MasterAgent(strategy=BASIC_STRATEGY)

prev_ball_pos = None
ball_vel      = [0.0, 0.0]
striker_mode  = 0
prev_striker_ch = None

RESET_PAUSE_STEPS = int(2000 / timestep)
pause_counter     = 0
in_pause          = False

STUCK_BALL_LIMIT = int(8000 / timestep)
stuck_ball_cnt   = 0
stuck_ball_ref   = None

print(f"[YellowSupervisor] Запущен. Стратегия: {BASIC_STRATEGY}")

step = 0
while supervisor.step(timestep) != -1:
    step += 1

    if ball_node is None:
        ball_node = supervisor.getFromDef("Ball")
        if ball_node is None: continue

    ball_pos_3d = ball_node.getPosition()
    ball_pos    = [ball_pos_3d[0], ball_pos_3d[1]]

    # ── Пауза ──
    if in_pause:
        pause_counter -= 1
        # Шлём stop своим роботам
        for ch in TEAM:
            cmd = {"channel": ch, "role": "stop",
                   "target_gps": [0, 0], "target_direction": [0, 0],
                   "mode": 0, "action": "pause"}
            emitter.setChannel(ch)
            emitter.send(json.dumps(cmd).encode("utf-8"))
        if pause_counter <= 0:
            in_pause = False
            master.action = "defense"
            prev_ball_pos = None; ball_vel = [0.0, 0.0]
            striker_mode = 0; prev_striker_ch = None
            stuck_ball_cnt = 0; stuck_ball_ref = None
        continue

    # ── Если мяч ЗА линией ворот — пауза (синхронизация с BlueSupervisor) ──
    bx_ball = ball_pos[0]
    if abs(bx_ball) > 1.10 or abs(ball_pos[1]) > HH + 0.05:
        in_pause = True
        pause_counter = RESET_PAUSE_STEPS
        for ch in TEAM:
            cmd = {"channel": ch, "role": "stop",
                   "target_gps": [0, 0], "target_direction": [0, 0],
                   "mode": 0, "action": "pause"}
            emitter.setChannel(ch)
            emitter.send(json.dumps(cmd).encode("utf-8"))
        continue

    # ── Скорость мяча ──
    if prev_ball_pos is not None:
        dt = timestep / 1000.0
        ball_vel = [(ball_pos[0] - prev_ball_pos[0]) / dt,
                    (ball_pos[1] - prev_ball_pos[1]) / dt]
    prev_ball_pos = ball_pos[:]

    # ── Таймер застревания ──
    if stuck_ball_ref is None: stuck_ball_ref = ball_pos[:]
    stuck_ball_cnt += 1
    if stuck_ball_cnt >= STUCK_BALL_LIMIT:
        dist_moved = np.hypot(ball_pos[0]-stuck_ball_ref[0],
                              ball_pos[1]-stuck_ball_ref[1])
        if dist_moved < 0.06:
            print("[YellowSupervisor] Мяч застрял — ресет")
            reset_all(ball_node, all_nodes)
            prev_ball_pos = None; ball_vel = [0, 0]
            striker_mode = 0; prev_striker_ch = None
        stuck_ball_cnt = 0; stuck_ball_ref = ball_pos[:]

    # ── Позиции ──
    our_data = {}
    for ch, node in robot_nodes.items():
        if node:
            p = node.getPosition()
            our_data[ch] = (p[0], p[1])
    opp_data = {}
    for ch, node in opp_nodes.items():
        if node:
            p = node.getPosition()
            opp_data[ch] = (p[0], p[1])
    if len(our_data) < 5: continue

    # ── Агент-мастер ──
    action = master.select_action(
        ball_pos, ball_vel,
        list(our_data.values()),
        list(opp_data.values())
    )

    # Сортировка по X (от малых к большим; idx[4] = самый правый = goalkeeper)
    sorted_robots     = sorted(our_data.items(), key=lambda kv: kv[1][0])
    sorted_for_master = [(ch, xy[0], xy[1]) for ch, xy in sorted_robots]

    roles = master.assign_roles(action, sorted_for_master)
    roles = master.override_closest_to_ball(roles, sorted_for_master, ball_pos)

    striker_ch = next((ch for ch, r in roles.items() if r == "striker"), None)
    if striker_ch != prev_striker_ch:
        striker_mode    = 0
        prev_striker_ch = striker_ch

    # ── Рассылка команд ──
    for ch, (rx, ry) in our_data.items():
        role = roles.get(ch, "midfielder")

        teammates = [list(pos) for c, pos in our_data.items() if c != ch]
        opponents = [list(pos) for pos in opp_data.values()]

        if role == "striker" and striker_ch is not None:
            sx, sy, sdx, sdy, striker_mode = striker_target(
                (rx, ry), ball_pos, striker_mode
            )
            cmd = {
                "channel":          ch,
                "target_gps":       [sx, sy],
                "target_direction": [sdx, sdy],
                "role":             "striker",
                "mode":             striker_mode,
                "action":           action,
                "teammates":        teammates,
                "opponents":        opponents,
            }
        else:
            target_gps, target_dir = get_target_for_role(
                role, ball_pos, our_data, OPP_GOAL_X, OUR_GOAL_X
            )
            cmd = {
                "channel":          ch,
                "target_gps":       target_gps,
                "target_direction": target_dir,
                "role":             role,
                "mode":             0,
                "action":           action,
                "teammates":        teammates,
                "opponents":        opponents,
            }

        emitter.setChannel(ch)
        emitter.send(json.dumps(cmd).encode("utf-8"))

    if step % (2000 // timestep) == 0:
        s_mode_str = f"S={striker_ch}m{striker_mode}" if striker_ch else "S=None"
        print(f"[YellowSupervisor] action={action:15s} | "
              f"ball=({ball_pos[0]:+.2f},{ball_pos[1]:+.2f}) | "
              f"{s_mode_str} | "
              f"roles={list(roles.values())}")