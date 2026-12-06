import pygame
import numpy as np
import colorsys
import sys
import json
import os
import glob
import traceback
from datetime import datetime

IS_ANDROID = hasattr(sys, 'getandroidapilevel') or ('ANDROID_ARGUMENT' in os.environ)

def log_crash(err_text):
    paths = list()
    if IS_ANDROID:
        base = os.environ.get('ANDROID_PRIVATE', '/data/data/org.example.polymersim/files')
        paths.append(os.path.join(base, 'crash.log'))
        paths.append('/sdcard/Download/polymersim_crash.log')
    paths.append('crash.log')
    for p in paths:
        try:
            d = os.path.dirname(p)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(p, 'w', encoding='utf-8') as f:
                f.write(err_text)
        except Exception:
            pass

def run_app():
    pygame.init()
    try:
        pygame.font.init()
    except Exception:
        pass

    if IS_ANDROID:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        WIDTH, HEIGHT = screen.get_size()
        if WIDTH < HEIGHT:
            WIDTH, HEIGHT = HEIGHT, WIDTH
    else:
        info = pygame.display.Info()
        WIDTH = min(info.current_w, 1000)
        HEIGHT = min(info.current_h, 800)
        screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)

    pygame.display.set_caption("Физика полимеров")
    clock = pygame.time.Clock()

    FPS = 60
    SAVE_DIR = "saves"
    DT = 0.005
    SUBSTEPS = 5
    GAMMA = 1.0
    FENE_K = 30.0
    FENE_R0 = 1.5
    SIGMA = 1.0
    EPSILON = 1.0
    CUTOFF = 2.5
    BOX_SIZE = 60.0
    WALL_K = 50.0
    MAX_FORCE = 500.0
    ZOOM_MIN = 0.2
    ZOOM_MAX = 10.0
    ZOOM_STEP = 1.15
    T_MIN, T_MAX = 0.0, 1000.0
    CHAINS_MIN, CHAINS_MAX = 1, 7
    TRAP_K = 80.0
    TRAP_MAX_F = 200.0
    SHEAR_RATE = 0.15
    GRAVITY_G = 0.12
    EFIELD_E = 0.12
    PICK_RADIUS = 3.0
    CL_K = 80.0
    CL_R0 = 1.5
    PVDF_SPIN_RATE = 6.0
    PVDF_COUPLING = 3.0
    PVDF_J = 2.0
    PVDF_ARROW_SCALE = 1.3
    FIELD_DEFAULT_RADIUS = 5.0
    FIELD_FORCE_SCALE = 8.0

    INTER_MODES = (("нет", 0.0), ("слабое", 0.3), ("обычное", 1.0), ("сильное", 3.0))

    class DummyFont:
        def render(self, text, antialias, color):
            return pygame.Surface((max(1, len(str(text)) * 8), 16), pygame.SRCALPHA)

    def find_android_font():
        for path in ("/system/fonts/Roboto-Regular.ttf", "/system/fonts/NotoSans-Regular.ttf", "/system/fonts/DroidSans.ttf"):
            if os.path.exists(path):
                return path
        return None

    ANDROID_FONT_PATH = find_android_font()
    _font = dict()

    def F(s, b=False):
        s = max(10, int(s))
        k = (s, b)
        if k not in _font:
            fnt = None
            try:
                if ANDROID_FONT_PATH:
                    fnt = pygame.font.Font(ANDROID_FONT_PATH, s)
                    fnt.set_bold(b)
                if fnt is None:
                    fnt = pygame.font.SysFont("sans", s, bold=b)
                if fnt is None:
                    fnt = pygame.font.Font(None, s)
            except Exception:
                fnt = DummyFont()
            _font[k] = fnt
        return _font[k]

    def _ui_scale():
        return max(0.85, HEIGHT / 800.0)

    fonts = dict()
    def _rebuild_fonts():
        _font.clear()
        s = _ui_scale()
        fonts['xs'] = F(int(12 * s))
        fonts['s'] = F(int(13 * s))
        fonts['b'] = F(int(17 * s), True)
        fonts['h'] = F(int(22 * s), True)
        fonts['help_small'] = F(int(11 * s))
        fonts['help_hdr'] = F(int(13 * s), True)
        fonts['btn'] = F(int(16 * s), True)

    _rebuild_fonts()

    BG_COLOR = (8, 9, 12)
    BEAD_OUTLINE = (0, 0, 0)
    UI_BG = (16, 18, 26)
    UI_LINE = (60, 70, 90)
    TEXT_COLOR = (225, 230, 240)
    TEXT_DIM = (150, 165, 190)
    TRAP_COLOR = (255, 230, 120)
    ANCHOR_COLOR = (140, 220, 255)
    CL_COLOR = (255, 200, 60)
    CL_SEL_COLOR = (255, 255, 255)
    BTN_COLOR = (40, 50, 70)
    BTN_ACTIVE = (80, 140, 200)

    state = {
        'n_chains': 2, 'n_per_chain': 100, 'temperature': 2.0, 'paused': False,
        'show_help': False, 'zoom': 1.0, 'trapped_bead': None, 'mouse_world': (0.0, 0.0),
        'anchored': dict(), 'shear_flow': False, 'gravity': False, 'efield': False,
        'inter_mode': 2, 'cross_link_mode': False, 'cross_link_first': None,
        'cross_links': list(), 'toast_msg': None, 'toast_until': 0,
        'field_sources': list(), 'field_edit_mode': False, 'creating_field': None,
        'pvdf_on': False, 'P_polarization': 0.0, 'ui_buttons': list(),
    }

    np.random.seed(42)
    sim = {'pos': None, 'vel': None, 'bond_i': None, 'bond_j': None, 'chain_id': None, 'spins': None}

    def make_chain(n, center):
        pts = [center.astype(np.float64).copy()]
        for i in range(n - 1):
            angle = i * 0.42
            step = np.array([np.cos(angle), np.sin(angle)]) * 0.85
            pts.append(pts[-1] + step)
        return np.array(pts)

    def reset_simulation():
        chains = list()
        for c in range(state['n_chains']):
            if state['n_chains'] == 1:
                offset = np.array([0.0, 0.0])
            else:
                angle = 2 * np.pi * c / state['n_chains']
                offset = np.array([np.cos(angle) * 8.0, np.sin(angle) * 8.0])
            chains.append(make_chain(state['n_per_chain'], offset))
        sim['pos'] = np.concatenate(chains, axis=0)
        sigma_v = np.sqrt(max(state['temperature'], 1e-6))
        sim['vel'] = np.random.normal(0.0, sigma_v, sim['pos'].shape)
        bi, bj = list(), list()
        for c in range(state['n_chains']):
            start = c * state['n_per_chain']
            for i in range(state['n_per_chain'] - 1):
                bi.append(start + i)
                bj.append(start + i + 1)
        sim['bond_i'] = np.array(bi, dtype=np.int64)
        sim['bond_j'] = np.array(bj, dtype=np.int64)
        sim['chain_id'] = np.repeat(np.arange(state['n_chains']), state['n_per_chain'])
        state['trapped_bead'] = None
        state['anchored'] = dict()
        state['cross_links'] = list()
        state['cross_link_first'] = None
        state['cross_link_mode'] = False
        state['creating_field'] = None
        state['P_polarization'] = 0.0
        angles = np.random.uniform(0, 2 * np.pi, len(sim['pos']))
        sim['spins'] = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    reset_simulation()

    def get_save_dir():
        if IS_ANDROID:
            base = os.environ.get('ANDROID_PRIVATE', '/data/data/org.example.polymersim/files')
            return os.path.join(base, SAVE_DIR)
        return SAVE_DIR

    def ensure_save_dir():
        try:
            os.makedirs(get_save_dir(), exist_ok=True)
        except Exception:
            pass

    def _toast(text, ms=2500):
        state['toast_msg'] = text
        state['toast_until'] = pygame.time.get_ticks() + ms

    def save_state(filename=None):
        ensure_save_dir()
        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(get_save_dir(), f"polymer_{ts}.json")
        data = {
            'format': 'polymer-sim', 'version': 2,
            'pos': sim['pos'].tolist(), 'vel': sim['vel'].tolist(),
            'spins': sim['spins'].tolist() if sim['spins'] is not None else None,
            'state': {
                'n_chains': state['n_chains'], 'n_per_chain': state['n_per_chain'],
                'temperature': state['temperature'], 'zoom': state['zoom'],
                'trapped_bead': state['trapped_bead'], 'shear_flow': state['shear_flow'],
                'gravity': state['gravity'], 'efield': state['efield'],
                'inter_mode': state['inter_mode'], 'cross_link_first': state['cross_link_first'],
                'anchored': {str(k): list(v) for k, v in state['anchored'].items()},
                'cross_links': [list(p) for p in state['cross_links']],
                'field_sources': [dict(s) for s in state['field_sources']],
                'pvdf_on': state['pvdf_on'], 'P_polarization': state['P_polarization'],
            }
        }
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            _toast("Сохранено")
            return filename
        except Exception as e:
            _toast(f"Ошибка: {e}", 4000)
            return None

    def load_state(filename):
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if data.get('format') != 'polymer-sim':
                raise ValueError("неизвестный формат")
            st = data['state']
            state['n_chains'] = int(st['n_chains'])
            state['n_per_chain'] = int(st['n_per_chain'])
            state['temperature'] = float(st['temperature'])
            state['zoom'] = float(st['zoom'])
            state['trapped_bead'] = st['trapped_bead']
            state['shear_flow'] = bool(st['shear_flow'])
            state['gravity'] = bool(st['gravity'])
            state['efield'] = bool(st['efield'])
            state['inter_mode'] = int(st['inter_mode'])
            state['cross_link_first'] = st['cross_link_first']
            state['anchored'] = {int(k): tuple(v) for k, v in st['anchored'].items()}
            state['cross_links'] = [list(p) for p in st['cross_links']]
            state['field_sources'] = [dict(s) for s in st.get('field_sources', list())]
            state['pvdf_on'] = bool(st.get('pvdf_on', False))
            state['P_polarization'] = float(st.get('P_polarization', 0.0))
            state['creating_field'] = None
            state['field_edit_mode'] = False
            sim['pos'] = np.array(data['pos'], dtype=np.float64)
            sim['vel'] = np.array(data['vel'], dtype=np.float64)
                        spins_data = data.get('spins')
            if spins_data is not None:
                sim['spins'] = np.array(spins_data, dtype=np.float64)
            else:
                angles = np.random.uniform(0, 2 * np.pi, len(sim['pos']))
                sim['spins'] = np.stack([np.cos(angles), np.sin(angles)], axis=1)
            bi, bj = list(), list()
            for c in range(state['n_chains']):
                start = c * state['n_per_chain']
                for i in range(state['n_per_chain'] - 1):
                    bi.append(start + i)
                    bj.append(start + i + 1)
            sim['bond_i'] = np.array(bi, dtype=np.int64)
            sim['bond_j'] = np.array(bj, dtype=np.int64)
            sim['chain_id'] = np.repeat(np.arange(state['n_chains']), state['n_per_chain'])
            _toast("Загружено")
            return True
        except Exception as e:
            _toast(f"Ошибка: {e}", 4000)
            return False

    def latest_save():
        ensure_save_dir()
        files = sorted(glob.glob(os.path.join(get_save_dir(), "polymer_*.json")))
        return files[-1] if files else None

    def pair_and_bond_forces(pos):
        forces = np.zeros_like(pos)
        bi, bj, cid = sim['bond_i'], sim['bond_j'], sim['chain_id']
        d = pos[bj] - pos[bi]
        r = np.linalg.norm(d, axis=1)
        r_safe = np.maximum(r, 1e-9)
        denom = np.maximum(1.0 - (r_safe * r_safe) / (FENE_R0 * FENE_R0), 1e-6)
        factor = np.clip(-FENE_K * r_safe / denom, -MAX_FORCE, MAX_FORCE)
        f_bond = factor[:, None] * d / r_safe[:, None]
        np.add.at(forces, bi, f_bond)
        np.add.at(forces, bj, -f_bond)
        for (i, j) in state['cross_links']:
            dv = pos[j] - pos[i]
            rr = max(float(np.linalg.norm(dv)), 1e-9)
            den = max(1.0 - (rr * rr) / (CL_R0 * CL_R0), 1e-6)
            fac = float(np.clip(-CL_K * rr / den, -MAX_FORCE, MAX_FORCE))
            fb = fac * dv / rr
            forces[i] += fb
            forces[j] -= fb
        diff = pos[None, :, :] - pos[:, None, :]
        r_sq = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(r_sq, np.inf)
        r_sq[bi, bj] = np.inf
        r_sq[bj, bi] = np.inf
        for (i, j) in state['cross_links']:
            r_sq[i, j] = np.inf
            r_sq[j, i] = np.inf
        r = np.sqrt(r_sq)
        r_safe = np.maximum(r, 1e-9)
        sr6 = (SIGMA / r_safe) ** 6
        sr12 = sr6 * sr6
        inter_mult = INTER_MODES[state['inter_mode']][1]
        same_chain = (cid[:, None] == cid[None, :])
        eps_factor = np.where(same_chain, 1.0, inter_mult)
        f_mag = 24.0 * EPSILON * eps_factor * (2.0 * sr12 - sr6) / r_safe
        f_mag = np.where(r < CUTOFF, f_mag, 0.0)
        f_mag = np.clip(f_mag, -MAX_FORCE, MAX_FORCE)
        unit = diff / r_safe[..., None]
        forces += -np.sum(f_mag[..., None] * unit, axis=1)
        return forces

    def wall_forces(pos):
        half = BOX_SIZE * 0.5
        f = np.zeros_like(pos)
        for dim in range(2):
            over = np.abs(pos[:, dim]) - half
            mask = over > 0
            if np.any(mask):
                sign = np.sign(pos[mask, dim])
                f[mask, dim] = -WALL_K * over[mask] * sign
        return f
    def external_forces(pos):
        f = np.zeros_like(pos)
        if state['gravity']:
            f[:, 1] += GRAVITY_G
        if state['efield']:
            f[:, 0] += EFIELD_E
        ti = state['trapped_bead']
        if ti is not None and 0 <= ti < len(pos):
            mx, my = state['mouse_world']
            dx = pos[ti, 0] - mx
            dy = pos[ti, 1] - my
            fx, fy = -TRAP_K * dx, -TRAP_K * dy
            n = np.hypot(fx, fy)
            if n > TRAP_MAX_F:
                fx *= TRAP_MAX_F / n
                fy *= TRAP_MAX_F / n
            f[ti, 0] += fx
            f[ti, 1] += fy
        return f

    def field_source_forces(pos):
        f = np.zeros_like(pos)
        for src in state['field_sources']:
            dx = pos[:, 0] - src['x']
            dy = pos[:, 1] - src['y']
            r2 = dx * dx + dy * dy
            profile = np.exp(-r2 / (2.0 * src['radius'] ** 2))
            f[:, 0] += src['fx'] * profile
            f[:, 1] += src['fy'] * profile
        return f

    def pvdf_forces(pos, spins_):
        f = np.zeros_like(pos)
        if spins_ is None or not state['pvdf_on'] or not state['field_sources']:
            return f
        for src in state['field_sources']:
            dx = pos[:, 0] - src['x']
            dy = pos[:, 1] - src['y']
            r2 = dx * dx + dy * dy
            profile = np.exp(-r2 / (2.0 * src['radius'] ** 2))
            p_dot_f = spins_[:, 0] * src['fx'] + spins_[:, 1] * src['fy']
            coef = -profile * p_dot_f / (src['radius'] ** 2) * PVDF_COUPLING
            f[:, 0] += coef * dx
            f[:, 1] += coef * dy
        return f

    def compute_all_forces(pos):
        f = pair_and_bond_forces(pos) + wall_forces(pos) + external_forces(pos)
        if state['pvdf_on']:
            return f + pvdf_forces(pos, sim['spins'])
        return f + field_source_forces(pos)

    def shear_flow_field(pos):
        v = np.zeros_like(pos)
        v[:, 0] = SHEAR_RATE * pos[:, 1]
        return v

    def integrate(pos, vel, T, dt):
        F_vec = compute_all_forces(pos)
        vel = vel + F_vec * (dt * 0.5)
        pos = pos + vel * (dt * 0.5)
        v_flow = shear_flow_field(pos) if state['shear_flow'] else 0.0
        c1 = np.exp(-GAMMA * dt)
        c2 = np.sqrt(max(T, 0.0) * (1 - c1 * c1))
        vel = v_flow + (vel - v_flow) * c1 + c2 * np.random.normal(0.0, 1.0, vel.shape)
        pos = pos + vel * (dt * 0.5)
        F_vec = compute_all_forces(pos)
        vel = vel + F_vec * (dt * 0.5)
        return pos, vel

    def update_spins(pos, T, dt):
        N = len(pos)
        spins = sim['spins']
        if spins is None or spins.shape[0] != N:
            angles = np.random.uniform(0, 2 * np.pi, N)
            sim['spins'] = np.stack([np.cos(angles), np.sin(angles)], axis=1)
            return
        local = np.zeros((N, 2))
        np.add.at(local, sim['bond_i'], spins[sim['bond_j']])
        np.add.at(local, sim['bond_j'], spins[sim['bond_i']])
        local *= PVDF_J
        if state['efield']:
            local[:, 0] += PVDF_COUPLING * EFIELD_E * 30.0
        mag = np.linalg.norm(local, axis=1)
        theta_old = np.arctan2(spins[:, 1], spins[:, 0])
        theta_target = np.arctan2(local[:, 1], local[:, 0])
        dtheta = np.where(mag > 1e-9, np.angle(np.exp(1j * (theta_target - theta_old))), 0.0)
        noise = np.sqrt(2.0 * max(T, 0.0) * dt) * np.random.normal(0.0, 1.0, N)
        theta_new = theta_old + PVDF_SPIN_RATE * dt * np.sin(dtheta) + noise
        sim['spins'] = np.stack([np.cos(theta_new), np.sin(theta_new)], axis=1)
        state['P_polarization'] = float(np.linalg.norm(sim['spins'].mean(axis=0)))

    def radius_of_gyration(pos, n_chains, n_per_chain):
        if n_chains == 1:
            com = pos.mean(axis=0)
            d = pos - com
            return float(np.sqrt((d * d).sum(axis=1).mean()))
        rgs = list()
        for c in range(n_chains):
            sub = pos[c * n_per_chain:(c + 1) * n_per_chain]
            com = sub.mean(axis=0)
            d = sub - com
            rgs.append(np.sqrt((d * d).sum(axis=1).mean()))
        return float(np.mean(rgs))

    def end_to_end_distance(pos, n_chains, n_per_chain):
        ds = list()
        for c in range(n_chains):
            s = c * n_per_chain
            e = s + n_per_chain - 1
            ds.append(np.linalg.norm(pos[e] - pos[s]))
        return float(np.mean(ds))

    def kinetic_temperature(vel):
        d = vel.shape[1]
        vf = vel - vel.mean(axis=0)
        return float(np.mean(np.sum(vf * vf, axis=1)) / d)
    def _play_area():
        top = int(105 * _ui_scale())
        btn_h = int(48 * _ui_scale())
        gap = int(4 * _ui_scale())
        bottom = HEIGHT - 3 * (btn_h + gap) - gap - int(10 * _ui_scale())
        return top, bottom

    def world_to_screen(p):
        top, bottom = _play_area()
        play_h = max(50, bottom - top)
        scale_base = min(WIDTH, play_h) / (BOX_SIZE * 1.05)
        scale = scale_base * state['zoom']
        return (WIDTH * 0.5 + p[:, 0] * scale, top + play_h * 0.5 + p[:, 1] * scale, scale)

    def screen_to_world(mx, my):
        top, bottom = _play_area()
        play_h = max(50, bottom - top)
        scale_base = min(WIDTH, play_h) / (BOX_SIZE * 1.05)
        scale = scale_base * state['zoom']
        return ((mx - WIDTH * 0.5) / scale, (my - (top + play_h * 0.5)) / scale)

    def find_bead_at_mouse(mx, my):
        p = sim['pos']
        d2 = (p[:, 0] - mx) ** 2 + (p[:, 1] - my) ** 2
        i = int(np.argmin(d2))
        if d2[i] < PICK_RADIUS * PICK_RADIUS:
            return i
        return None

    def chain_color(c, n_chains):
        if n_chains == 1:
            return (200, 80, 100)
        hue = (c / n_chains + 0.05) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
        return (int(r * 255), int(g * 255), int(b * 255))

    def render():
        p = sim['pos']
        bi, bj, cid, spins = sim['bond_i'], sim['bond_j'], sim['chain_id'], sim['spins']
        screen.fill(BG_COLOR)
        xs, ys, scale = world_to_screen(p)
        bead_r_px = max(2, min(60, int(round(SIGMA * 0.5 * scale))))
        inner_r = max(1, bead_r_px - 1)
        for k in range(len(bi)):
            i, j = int(bi[k]), int(bj[k])
            c_idx = int(k // max(1, state['n_per_chain'] - 1)) if state['n_chains'] > 1 else 0
            col = chain_color(c_idx, state['n_chains'])
            pygame.draw.line(screen, (col[0] // 3, col[1] // 3, col[2] // 3), (int(xs[i]), int(ys[i])), (int(xs[j]), int(ys[j])), 2)
        for (i, j) in state['cross_links']:
            pygame.draw.line(screen, CL_COLOR, (int(xs[i]), int(ys[i])), (int(xs[j]), int(ys[j])), 3)
        for k in range(len(p)):
            cx, cy = int(xs[k]), int(ys[k])
            if not (-bead_r_px <= cx < WIDTH + bead_r_px and -bead_r_px <= cy < HEIGHT + bead_r_px):
                continue
            if state['n_chains'] == 1:
                t = k / max(1, len(p) - 1)
                r, g, b = colorsys.hsv_to_rgb(0.95 - 0.65 * t, 0.72, 1.0)
                col = (int(r * 255), int(g * 255), int(b * 255))
            else:
                col = chain_color(int(cid[k]), state['n_chains'])
            pygame.draw.circle(screen, BEAD_OUTLINE, (cx, cy), bead_r_px)
            pygame.draw.circle(screen, col, (cx, cy), inner_r)
        if state['pvdf_on'] and spins is not None and len(spins) == len(p):
            arrow = max(4, int(bead_r_px * PVDF_ARROW_SCALE))
            for j in range(len(p)):
                bx, by = int(xs[j]), int(ys[j])
                ex, ey = int(bx + spins[j, 0] * arrow), int(by + spins[j, 1] * arrow)
                hue = (np.arctan2(spins[j, 1], spins[j, 0]) / (2 * np.pi) + 0.5) % 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
                pygame.draw.line(screen, (int(r * 255), int(g * 255), int(b * 255)), (bx, by), (ex, ey), 2)
        fi = state['cross_link_first']
        if fi is not None and 0 <= fi < len(p):
            pygame.draw.circle(screen, CL_SEL_COLOR, (int(xs[fi]), int(ys[fi])), bead_r_px + 4, 2)
        for i in state['anchored']:
            pygame.draw.circle(screen, ANCHOR_COLOR, (int(xs[i]), int(ys[i])), bead_r_px + 3, 2)
        ti = state['trapped_bead']
        if ti is not None and 0 <= ti < len(p):
            pygame.draw.circle(screen, TRAP_COLOR, (int(xs[ti]), int(ys[ti])), bead_r_px + 6, 2)
        half = BOX_SIZE * 0.5
        x0, y0, _ = world_to_screen(np.array([[-half, -half]]))
        x1, y1, _ = world_to_screen(np.array([[half, half]]))
        pygame.draw.rect(screen, (35, 40, 55), pygame.Rect(int(x0[0]), int(y0[0]), int(x1[0] - x0[0]), int(y1[0] - y0[0])), 1)
        for src in state['field_sources']:
            sxs, sys_, _ = world_to_screen(np.array([[src['x'], src['y']]]))
            cx, cy = int(sxs[0]), int(sys_[0])
            rr = int(src['radius'] * scale)
            if rr > 0:
                pygame.draw.circle(screen, (70, 110, 160), (cx, cy), rr, 1)
            fx, fy = src['fx'], src['fy']
            norm = max(np.hypot(fx, fy), 1e-9)
            L = min(40, 10 + 6 * norm)
            ex, ey = int(cx + fx / norm * L), int(cy + fy / norm * L)
            col = (255, 160, 60) if state['pvdf_on'] else (120, 200, 255)
            pygame.draw.circle(screen, col, (cx, cy), 5, 2)
            pygame.draw.line(screen, col, (cx, cy), (ex, ey), 2)
        if state['creating_field'] is not None:
            x0c, y0c = state['creating_field']['x0'], state['creating_field']['y0']
            mxw, myw = state['mouse_world']
            xs0, ys0, _ = world_to_screen(np.array([[x0c, y0c]]))
            xs1, ys1, _ = world_to_screen(np.array([[mxw, myw]]))
            sx0, sy0 = int(xs0[0]), int(ys0[0])
            sx1, sy1 = int(xs1[0]), int(ys1[0])
            pygame.draw.line(screen, (255, 230, 100), (sx0, sy0), (sx1, sy1), 2)
            pygame.draw.circle(screen, (255, 230, 100), (sx0, sy0), 4)
    def fmt_T(T):
        if T < 10.0:
            return f"{T:.2f}"
        if T < 100.0:
            return f"{T:.1f}"
        return f"{T:.0f}"

    def draw_ui():
        p, v = sim['pos'], sim['vel']
        N = len(p)
        Rg = radius_of_gyration(p, state['n_chains'], state['n_per_chain'])
        Ree = end_to_end_distance(p, state['n_chains'], state['n_per_chain'])
        T_kin = kinetic_temperature(v)
        hdr_h = int(92 * _ui_scale())
        pygame.draw.rect(screen, UI_BG, (0, 0, WIDTH, hdr_h))
        pygame.draw.line(screen, UI_LINE, (0, hdr_h), (WIDTH, hdr_h), 1)
        screen.blit(fonts['h'].render("ПОЛИМЕРНЫЕ ЦЕПИ", True, TEXT_COLOR), (16, 8))
        screen.blit(fonts['s'].render(f"N={N} | цепей:{state['n_chains']} | T={fmt_T(state['temperature'])} (T_kin={fmt_T(T_kin)}) | Rg={Rg:.1f} | Ree={Ree:.1f}", True, TEXT_DIM), (16, 38))
        inter_name = INTER_MODES[state['inter_mode']][0]
        screen.blit(fonts['s'].render(f"межцепное: {inter_name} | сшивки:{len(state['cross_links'])} | якоря:{len(state['anchored'])} | полей:{len(state['field_sources'])}", True, TEXT_DIM), (16, 60))
        if state['pvdf_on']:
            P = state['P_polarization']
            col = (int(80 + 175 * P), int(220 - 120 * P), int(80 + 60 * P))
            s = fonts['b'].render(f"ПВДФ P={P:.2f}", True, col)
            screen.blit(s, (WIDTH - s.get_width() - 16, 10))
        for rect, label, callback in state['ui_buttons']:
            active = (label == "||" and state['paused']) or (label == "P" and state['field_edit_mode']) or (label == "V" and state['pvdf_on']) or (label == "X" and state['cross_link_mode']) or (label == "F" and state['shear_flow']) or (label == "G" and state['gravity']) or (label == "E" and state['efield']) or (label == "?" and state['show_help'])
            pygame.draw.rect(screen, BTN_ACTIVE if active else BTN_COLOR, rect)
            pygame.draw.rect(screen, UI_LINE, rect, 1)
            text = fonts['btn'].render(label, True, TEXT_COLOR)
            screen.blit(text, (rect.centerx - text.get_width() // 2, rect.centery - text.get_height() // 2))
        if state['paused']:
            p_txt = fonts['h'].render("|| ПАУЗА", True, (255, 200, 80))
            screen.blit(p_txt, (WIDTH // 2 - p_txt.get_width() // 2, 120))
        if state['toast_msg'] and pygame.time.get_ticks() < state['toast_until']:
            s = fonts['b'].render(state['toast_msg'], True, (255, 240, 180))
            r = pygame.Rect(WIDTH // 2 - s.get_width() // 2 - 12, HEIGHT - 200, s.get_width() + 24, 30)
            pygame.draw.rect(screen, UI_BG, r)
            pygame.draw.rect(screen, CL_COLOR, r, 1)
            screen.blit(s, (r.x + 12, r.y + 5))
        if state['show_help']:
            draw_help()

    def draw_help():
        lines = (
            "ФИЗИКА ПОЛИМЕРОВ — мобильная версия", "",
            "Управление: тап по бусине — пинцет; кнопки внизу — режимы",
            "|| пауза  R сброс  T+/T- темп.  S сохр.  L загр.  ? справка",
            "P поле  V ПВДФ  X сшивка  Z снять  F сдвиг  G грав.  E поле",
            "I межцепн.  C+/C- цепи  +/- зум  U якоря  D поля",
        )
        pad = 12
        lh = int(18 * _ui_scale())
        w = min(WIDTH - 28, int(560 * _ui_scale()))
        h = len(lines) * lh + pad * 2
        x0 = WIDTH - w - 14
        y0 = int(105 * _ui_scale())
        ov = pygame.Surface((w, h), pygame.SRCALPHA)
        ov.fill((*UI_BG, 245))
        screen.blit(ov, (x0, y0))
        pygame.draw.rect(screen, UI_LINE, (x0, y0, w, h), 1)
        for i, line in enumerate(lines):
            fnt = fonts['help_hdr'] if i == 0 else fonts['help_small']
            col = TEXT_COLOR if i == 0 else (190, 205, 225)
            screen.blit(fnt.render(line, True, col), (x0 + pad, y0 + pad + i * lh))

    def toggle_pause():
        state['paused'] = not state['paused']

    def reset_sim():
        reset_simulation()

    def inc_temp():
        state['temperature'] = min(T_MAX, state['temperature'] + max(0.1, state['temperature'] * 0.15))

    def dec_temp():
        state['temperature'] = max(T_MIN, state['temperature'] - max(0.1, state['temperature'] * 0.15))

    def toggle_field_mode():
        state['field_edit_mode'] = not state['field_edit_mode']
        state['cross_link_mode'] = False
        state['creating_field'] = None

    def toggle_pvdf():
        state['pvdf_on'] = not state['pvdf_on']
        _toast("ПВДФ вкл" if state['pvdf_on'] else "ПВДФ выкл")

    def toggle_flag(flag):
        state[flag] = not state[flag]

    def toggle_cross():
        state['cross_link_mode'] = not state['cross_link_mode']
        state['cross_link_first'] = None
        state['field_edit_mode'] = False
        state['creating_field'] = None

    def clear_cross():
        state['cross_links'] = list()
        state['cross_link_first'] = None

    def add_chain():
        if state['n_chains'] < CHAINS_MAX:
            state['n_chains'] += 1
            reset_simulation()

    def remove_chain():
        if state['n_chains'] > CHAINS_MIN:
            state['n_chains'] -= 1
            reset_simulation()

    def cycle_inter():
        state['inter_mode'] = (state['inter_mode'] + 1) % len(INTER_MODES)

    def zoom_in():
        state['zoom'] = min(ZOOM_MAX, state['zoom'] * ZOOM_STEP)

    def zoom_out():
        state['zoom'] = max(ZOOM_MIN, state['zoom'] / ZOOM_STEP)

    def clear_anchors():
        state['anchored'] = dict()

    def clear_fields():
        state['field_sources'] = list()

    def toggle_help():
        state['show_help'] = not state['show_help']

    def load_last():
        p = latest_save()
        if p:
            load_state(p)
        else:
            _toast("Нет сохранений")

    def build_ui_buttons():
        btns = list()
        btn_w = int(60 * _ui_scale())
        btn_h = int(48 * _ui_scale())
        gap = int(4 * _ui_scale())
        y_base = HEIGHT - gap
        rows = (
            (("||", toggle_pause), ("R", reset_sim), ("T+", inc_temp), ("T-", dec_temp), ("S", lambda: save_state()), ("L", load_last), ("P", toggle_field_mode), ("V", toggle_pvdf)),
            (("F", lambda: toggle_flag('shear_flow')), ("G", lambda: toggle_flag('gravity')), ("E", lambda: toggle_flag('efield')), ("X", toggle_cross), ("Z", clear_cross), ("C+", add_chain), ("C-", remove_chain), ("?", toggle_help)),
            (("I", cycle_inter), ("+", zoom_in), ("-", zoom_out), ("U", clear_anchors), ("D", clear_fields), ("H", toggle_help)),
        )
        for r_idx, row in enumerate(rows):
            bx = gap
            by = y_base - (r_idx + 1) * (btn_h + gap)
            for label, cb in row:
                btns.append((pygame.Rect(bx, by, btn_w, btn_h), label, cb))
                bx += btn_w + gap
        state['ui_buttons'] = btns

    build_ui_buttons()
    dragging = False
    warmup_steps = 80

    while True:
        clock.tick(FPS)
        if warmup_steps > 0:
            for _ in range(10):
                sim['pos'], sim['vel'] = integrate(sim['pos'], sim['vel'], state['temperature'], DT)
            warmup_steps -= 10

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.VIDEORESIZE:
                if IS_ANDROID:
                    WIDTH, HEIGHT = screen.get_size()
                else:
                    WIDTH = max(800, event.w)
                    HEIGHT = max(600, event.h)
                    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
                _rebuild_fonts()
                build_ui_buttons()
                continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_SPACE:
                    toggle_pause()
                elif event.key == pygame.K_r:
                    reset_sim()
                elif event.key == pygame.K_h:
                    toggle_help()
            elif event.type == pygame.MOUSEBUTTONDOWN and not IS_ANDROID:
                mx, my = event.pos
                consumed = False
                for rect, label, cb in state['ui_buttons']:
                    if rect.collidepoint(mx, my):
                        cb()
                        consumed = True
                        break
                if consumed:
                    continue
                wx, wy = screen_to_world(mx, my)
                state['mouse_world'] = (wx, wy)
                if state['field_edit_mode']:
                    state['creating_field'] = {'x0': wx, 'y0': wy}
                elif state['cross_link_mode']:
                    i = find_bead_at_mouse(wx, wy)
                    if i is not None:
                        if state['cross_link_first'] is None:
                            state['cross_link_first'] = i
                        else:
                            j = state['cross_link_first']
                            if i != j:
                                pair = tuple(sorted((i, j)))
                                if not any(tuple(sorted(p)) == pair for p in state['cross_links']):
                                    state['cross_links'].append([i, j])
                            state['cross_link_first'] = None
                else:
                    i = find_bead_at_mouse(wx, wy)
                    if i is not None:
                        state['trapped_bead'] = i
                        dragging = True
            elif event.type == pygame.MOUSEMOTION and not IS_ANDROID:
                state['mouse_world'] = screen_to_world(*event.pos)
            elif event.type == pygame.MOUSEBUTTONUP and not IS_ANDROID:
                if event.button == 1:
                    if state['creating_field'] is not None:
                        x0, y0 = state['creating_field']['x0'], state['creating_field']['y0']
                                                x1, y1 = state['mouse_world']
                        dx, dy = x1 - x0, y1 - y0
                        length = float(np.hypot(dx, dy))
                        if length > 1.0:
                            radius = max(2.0, min(length, FIELD_DEFAULT_RADIUS * 3))
                            fx = dx / length * FIELD_FORCE_SCALE * min(length, 10.0)
                            fy = dy / length * FIELD_FORCE_SCALE * min(length, 10.0)
                            state['field_sources'].append({'x': float(x0), 'y': float(y0), 'fx': float(fx), 'fy': float(fy), 'radius': float(radius)})
                            _toast("Поле добавлено")
                        state['creating_field'] = None
                    elif dragging:
                        state['trapped_bead'] = None
                        dragging = False
            elif event.type == pygame.FINGERDOWN:
                tx, ty = int(event.x * WIDTH), int(event.y * HEIGHT)
                consumed = False
                for rect, label, cb in state['ui_buttons']:
                    if rect.collidepoint(tx, ty):
                        cb()
                        consumed = True
                        break
                if consumed:
                    continue
                wx, wy = screen_to_world(tx, ty)
                state['mouse_world'] = (wx, wy)
                if state['field_edit_mode']:
                    state['creating_field'] = {'x0': wx, 'y0': wy}
                elif state['cross_link_mode']:
                    i = find_bead_at_mouse(wx, wy)
                    if i is not None:
                        if state['cross_link_first'] is None:
                            state['cross_link_first'] = i
                        else:
                            j = state['cross_link_first']
                            if i != j:
                                pair = tuple(sorted((i, j)))
                                if not any(tuple(sorted(p)) == pair for p in state['cross_links']):
                                    state['cross_links'].append([i, j])
                            state['cross_link_first'] = None
                else:
                    i = find_bead_at_mouse(wx, wy)
                    if i is not None:
                        state['trapped_bead'] = i
                        dragging = True
            elif event.type == pygame.FINGERMOTION:
                state['mouse_world'] = screen_to_world(int(event.x * WIDTH), int(event.y * HEIGHT))
            elif event.type == pygame.FINGERUP:
                if state['creating_field'] is not None:
                    x0, y0 = state['creating_field']['x0'], state['creating_field']['y0']
                    x1, y1 = state['mouse_world']
                    dx, dy = x1 - x0, y1 - y0
                    length = float(np.hypot(dx, dy))
                    if length > 1.0:
                        radius = max(2.0, min(length, FIELD_DEFAULT_RADIUS * 3))
                        fx = dx / length * FIELD_FORCE_SCALE * min(length, 10.0)
                        fy = dy / length * FIELD_FORCE_SCALE * min(length, 10.0)
                        state['field_sources'].append({'x': float(x0), 'y': float(y0), 'fx': float(fx), 'fy': float(fy), 'radius': float(radius)})
                        _toast("Поле добавлено")
                    state['creating_field'] = None
                if dragging:
                    state['trapped_bead'] = None
                    dragging = False

        if not state['paused']:
            if state['pvdf_on']:
                update_spins(sim['pos'], state['temperature'], DT * SUBSTEPS)
            for _ in range(SUBSTEPS):
                sim['pos'], sim['vel'] = integrate(sim['pos'], sim['vel'], state['temperature'], DT)
            for i, (ax, ay) in state['anchored'].items():
                sim['pos'][i, 0] = ax
                sim['pos'][i, 1] = ay
                sim['vel'][i, 0] = 0.0
                sim['vel'][i, 1] = 0.0

        render()
        draw_ui()
        pygame.display.flip()

if __name__ == "__main__":
    try:
        run_app()
    except Exception:
        log_crash(traceback.format_exc())


