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
        base = os.environ.get(
            'ANDROID_PRIVATE',
            '/data/data/org.example.polymersim/files',
        )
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

    FPS, SAVE_DIR, DT, SUBSTEPS, GAMMA = 60, "saves", 0.005, 5, 1.0
    FENE_K, FENE_R0, SIGMA, EPSILON, CUTOFF = 30.0, 1.5, 1.0, 1.0, 2.5
    BOX_SIZE, WALL_K, MAX_FORCE = 60.0, 50.0, 500.0
    ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 0.2, 10.0, 1.15
    T_MIN, T_MAX, CHAINS_MIN, CHAINS_MAX = 0.0, 1000.0, 1, 7
    TRAP_K, TRAP_MAX_F = 80.0, 200.0
    SHEAR_RATE, GRAVITY_G, EFIELD_E = 0.15, 0.12, 0.12
    PICK_RADIUS, CL_K, CL_R0 = 3.0, 80.0, 1.5
    PVDF_SPIN_RATE, PVDF_COUPLING = 6.0, 3.0
    PVDF_J, PVDF_ARROW_SCALE = 2.0, 1.3
    FIELD_DEFAULT_RADIUS, FIELD_FORCE_SCALE = 5.0, 8.0
    INTER_MODES = (
        ("нет", 0.0),
        ("слабое", 0.3),
        ("обычное", 1.0),
        ("сильное", 3.0),
    )

    class DummyFont:
        def render(self, text, antialias, color):
            return pygame.Surface(
                (max(1, len(str(text)) * 8), 16), pygame.SRCALPHA
            )

    def find_android_font():
        for path in (
            "/system/fonts/Roboto-Regular.ttf",
            "/system/fonts/NotoSans-Regular.ttf",
            "/system/fonts/DroidSans.ttf",
        ):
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

    BG_COLOR, BEAD_OUTLINE = (8, 9, 12), (0, 0, 0)
    UI_BG, UI_LINE = (16, 18, 26), (60, 70, 90)
    TEXT_COLOR, TEXT_DIM = (225, 230, 240), (150, 165, 190)
    TRAP_COLOR, ANCHOR_COLOR = (255, 230, 120), (140, 220, 255)
    CL_COLOR, CL_SEL_COLOR = (255, 200, 60), (255, 255, 255)
    BTN_COLOR, BTN_ACTIVE = (40, 50, 70), (80, 140, 200)

    state = {
        'n_chains': 2,
        'n_per_chain': 100,
        'temperature': 2.0,
        'paused': False,
        'show_help': False,
        'zoom': 1.0,
        'trapped_bead': None,
        'mouse_world': (0.0, 0.0),
        'anchored': dict(),
        'shear_flow': False,
        'gravity': False,
        'efield': False,
        'inter_mode': 2,
        'cross_link_mode': False,
        'cross_link_first': None,
        'cross_links': list(),
        'toast_msg': None,
        'toast_until': 0,
        'field_sources': list(),
        'field_edit_mode': False,
        'creating_field': None,
        'pvdf_on': False,
        'P_polarization': 0.0,
        'ui_buttons': list(),
    }

    np.random.seed(42)
    sim = {
        'pos': None,
        'vel': None,
        'bond_i': None,
        'bond_j': None,
        'chain_id': None,
        'spins': None,
    }

    def make_chain(n, center):
        pts = [center.astype(np.float64).copy()]
        for i in range(n - 1):
            angle = i * 0.42
            pts.append(pts[-1] + np.array([np.cos(angle), np.sin(angle)]) * 0.85)
        return np.array(pts)

    def reset_simulation():
        chains = list()
        for c in range(state['n_chains']):
            if state['n_chains'] == 1:
                offset = np.array([0.0, 0.0])
            else:
                offset = np.array([
                    np.cos(2 * np.pi * c / state['n_chains']) * 8.0,
                    np.sin(2 * np.pi * c / state['n_chains']) * 8.0,
                ])
            chains.append(make_chain(state['n_per_chain'], offset))
        sim['pos'] = np.concatenate(chains, axis=0)
        sim['vel'] = np.random.normal(
            0.0,
            np.sqrt(max(state['temperature'], 1e-6)),
            sim['pos'].shape,
        )
        bi, bj = list(), list()
        for c in range(state['n_chains']):
            start = c * state['n_per_chain']
            for i in range(state['n_per_chain'] - 1):
                bi.append(start + i)
                bj.append(start + i + 1)
        sim['bond_i'] = np.array(bi, dtype=np.int64)
        sim['bond_j'] = np.array(bj, dtype=np.int64)
        sim['chain_id'] = np.repeat(
            np.arange(state['n_chains']),
            state['n_per_chain'],
        )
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
            return os.path.join(
                os.environ.get(
                    'ANDROID_PRIVATE',
                    '/data/data/org.example.polymersim/files',
                ),
                SAVE_DIR,
            )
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
            filename = os.path.join(
                get_save_dir(),
                f"polymer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            )
        data = {
            'format': 'polymer-sim',
            'version': 2,
            'pos': sim['pos'].tolist(),
            'vel': sim['vel'].tolist(),
            'spins': (
                sim['spins'].tolist() if sim['spins'] is not None else None
            ),
            'state': {
                'n_chains': state['n_chains'],
                'n_per_chain': state['n_per_chain'],
                'temperature': state['temperature'],
                'zoom': state['zoom'],
                'trapped_bead': state['trapped_bead'],
                'shear_flow': state['shear_flow'],
                'gravity': state['gravity'],
                'efield': state['efield'],
                'inter_mode': state['inter_mode'],
                'cross_link_first': state['cross_link_first'],
                'anchored': {
                    str(k): list(v) for k, v in state['anchored'].items()
                },
                'cross_links': [list(p) for p in state['cross_links']],
                'field_sources': [dict(s) for s in state['field_sources']],
                'pvdf_on': state['pvdf_on'],
                'P_polarization': state['P_polarization'],
            },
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
            state['anchored'] = {
                int(k): tuple(v) for k, v in st['anchored'].items()
            }
            state['cross_links'] = [list(p) for p in st['cross_links']]
            state['field_sources'] = [
                dict(s) for s in st.get('field_sources', list())
            ]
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
                sim['spins'] = np.stack(
                    [np.cos(angles), np.sin(angles)], axis=1
                )

            bi, bj = list(), list()
            for c in range(state['n_chains']):
                start = c * state['n_per_chain']
                for i in range(state['n_per_chain'] - 1):
                    bi.append(start + i)
                    bj.append(start + i + 1)
            sim['bond_i'] = np.array(bi, dtype=np.int64)
            sim['bond_j'] = np.array(bj, dtype=np.int64)
            sim['chain_id'] = np.repeat(
                np.arange(state['n_chains']),
                state['n_per_chain'],
            )

            _toast("Загружено")
            return True
        except Exception as e:
            _toast(f"Ошибка: {e}", 4000)
            return False

    def latest_save():
        ensure_save_dir()
        files = sorted(
            glob.glob(os.path.join(get_save_dir(), "polymer_*.json"))
        )
        return files[-1] if files else None

    def pair_and_bond_forces(pos):
        forces = np.zeros_like(pos)
        bi, bj, cid = sim['bond_i'], sim['bond_j'], sim['chain_id']

        # Упругие связи (FENE)
        d = pos[bj] - pos[bi]
        r_safe = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        denom = np.maximum(
            1.0 - (r_safe * r_safe) / (FENE_R0 * FENE_R0), 1e-6
        )
        f_bond = (
            np.clip(-FENE_K * r_safe / denom, -MAX_FORCE, MAX_FORCE)[:, None]
            * d / r_safe[:, None]
        )
        np.add.at(forces, bi, f_bond)
        np.add.at(forces, bj, -f_bond)

        # Кросс-линки
        for (i, j) in state['cross_links']:
            dv = pos[j] - pos[i]
            rr = max(float(np.linalg.norm(dv)), 1e-9)
            den = max(1.0 - (rr * rr) / (CL_R0 * CL_R0), 1e-6)
            fb = float(np.clip(-CL_K * rr / den, -MAX_FORCE, MAX_FORCE)) * dv / rr
            forces[i] += fb
            forces[j] -= fb

        # Парные взаимодействия Леннард-Джонса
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
        eps_factor = np.where(
            cid[:, None] == cid[None, :],
            1.0,
            INTER_MODES[state['inter_mode']][1],
        )
        f_mag = np.clip(
            np.where(
                r < CUTOFF,
                24.0 * EPSILON * eps_factor
                * (2.0 * sr6 * sr6 - sr6) / r_safe,
                0.0,
            ),
            -MAX_FORCE,
            MAX_FORCE,
        )
        forces += -np.sum(
            f_mag[..., None] * (diff / r_safe[..., None]), axis=1
        )
        return forces

    def wall_forces(pos):
        half = BOX_SIZE * 0.5
        f = np.zeros_like(pos)
        for dim in range(2):
            over = np.abs(pos[:, dim]) - half
            mask = over > 0
            if np.any(mask):
                f[mask, dim] = (
                    -WALL_K * over[mask] * np.sign(pos[mask, dim])
                )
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
            fx = -TRAP_K * (pos[ti, 0] - mx)
            fy = -TRAP_K * (pos[ti, 1] - my)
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
            profile = np.exp(
                -(dx * dx + dy * dy) / (2.0 * src['radius'] ** 2)
            )
            f[:, 0] += src['fx'] * profile
            f[:, 1] += src['fy'] * profile
        return f

    def pvdf_forces(pos, spins_):
        f = np.zeros_like(pos)
        if (
            spins_ is None
            or not state['pvdf_on']
            or not state['field_sources']
        ):
            return f
        for src in state['field_sources']:
            dx = pos[:, 0] - src['x']
            dy = pos[:, 1] - src['y']
            profile = np.exp(
                -(dx * dx + dy * dy) / (2.0 * src['radius'] ** 2)
            )
            coef = (
                -profile
                * (spins_[:, 0] * src['fx'] + spins_[:, 1] * src['fy'])
                / (src['radius'] ** 2)
                * PVDF_COUPLING
            )
            f[:, 0] += coef * dx
            f[:, 1] += coef * dy
        return f

    def compute_all_forces(pos):
        f = (
            pair_and_bond_forces(pos)
            + wall_forces(pos)
            + external_forces(pos)
        )
        if state['pvdf_on']:
            return f + pvdf_forces(pos, sim['spins'])
        return f + field_source_forces(pos)

    def integrate(pos, vel, T, dt):
        vel = vel + compute_all_forces(pos) * (dt * 0.5)
        pos = pos + vel * (dt * 0.5)

        if state['shear_flow']:
            v_flow = np.column_stack(
                (SHEAR_RATE * pos[:, 1], np.zeros(len(pos)))
            )
        else:
            v_flow = 0.0

        c1 = np.exp(-GAMMA * dt)
        c2 = np.sqrt(max(T, 0.0) * (1 - c1 * c1))
        vel = (
            v_flow
            + (vel - v_flow) * c1
            + c2 * np.random.normal(0.0, 1.0, vel.shape)
        )

        pos = pos + vel * (dt * 0.5)
        vel = vel + compute_all_forces(pos) * (dt * 0.5)
        return pos, vel

    def update_spins(pos, T, dt):
        N, spins = len(pos), sim['spins']
        if spins is None or spins.shape[0] != N:
            angles = np.random.uniform(0, 2 * np.pi, N)
            sim['spins'] = np.stack(
                [np.cos(angles), np.sin(angles)], axis=1
            )
            return

        local = np.zeros((N, 2))
        np.add.at(local, sim['bond_i'], spins[sim['bond_j']])
        np.add.at(local, sim['bond_j'], spins[sim['bond_i']])
        local *= PVDF_J
        if state['efield']:
            local[:, 0] += PVDF_COUPLING * EFIELD_E * 30.0

        mag = np.linalg.norm(local, axis=1)
        theta_old = np.arctan2(spins[:, 1], spins[:, 0])
        dtheta = np.where(
            mag > 1e-9,
            np.angle(
                np.exp(1j * (np.arctan2(local[:, 1], local[:, 0]) - theta_old))
            ),
            0.0,
        )
        theta_new = (
            theta_old
            + PVDF_SPIN_RATE * dt * np.sin(dtheta)
            + np.sqrt(2.0 * max(T, 0.0) * dt)
            * np.random.normal(0.0, 1.0, N)
        )
        sim['spins'] = np.stack(
            [np.cos(theta_new), np.sin(theta_new)], axis=1
        )
        state['P_polarization'] = float(
            np.linalg.norm(sim['spins'].mean(axis=0))
        )

    def _play_area():
        s = _ui_scale()
        return (
            int(105 * s),
            HEIGHT - 3 * (int(48 * s) + int(4 * s)) - int(14 * s),
        )

    def world_to_screen(p):
        top, bottom = _play_area()
        play_h = max(50, bottom - top)
        scale = (min(WIDTH, play_h) / (BOX_SIZE * 1.05)) * state['zoom']
        return (
            WIDTH * 0.5 + p[:, 0] * scale,
            top + play_h * 0.5 + p[:, 1] * scale,
            scale,
        )

    def screen_to_world(mx, my):
        top, bottom = _play_area()
        play_h = max(50, bottom - top)
        scale = (min(WIDTH, play_h) / (BOX_SIZE * 1.05)) * state['zoom']
        return (
            (mx - WIDTH * 0.5) / scale,
            (my - (top + play_h * 0.5)) / scale,
        )

    def find_bead_at_mouse(mx, my):
        p = sim['pos']
        d2 = (p[:, 0] - mx) ** 2 + (p[:, 1] - my) ** 2
        i = int(np.argmin(d2))
        return i if d2[i] < PICK_RADIUS * PICK_RADIUS else None

    def chain_color(c, n_chains):
        if n_chains == 1:
            return (200, 80, 100)
        r, g, b = colorsys.hsv_to_rgb(
            (c / n_chains + 0.05) % 1.0, 0.75, 0.95
        )
        return (int(r * 255), int(g * 255), int(b * 255))

    def render():
        p = sim['pos']
        bi, bj = sim['bond_i'], sim['bond_j']
        cid, spins = sim['chain_id'], sim['spins']
        screen.fill(BG_COLOR)
        xs, ys, scale = world_to_screen(p)
        bead_r_px = max(2, min(60, int(round(SIGMA * 0.5 * scale))))
        inner_r = max(1, bead_r_px - 1)

        # Связи
        for k in range(len(bi)):
            i, j = int(bi[k]), int(bj[k])
            if state['n_chains'] > 1:
                chain_idx = int(k // max(1, state['n_per_chain'] - 1))
            else:
                chain_idx = 0
            col = chain_color(chain_idx, state['n_chains'])
            pygame.draw.line(
                screen,
                (col[0] // 3, col[1] // 3, col[2] // 3),
                (int(xs[i]), int(ys[i])),
                (int(xs[j]), int(ys[j])),
                2,
            )

        # Кросс-линки
        for (i, j) in state['cross_links']:
            pygame.draw.line(
                screen,
                CL_COLOR,
                (int(xs[i]), int(ys[i])),
                (int(xs[j]), int(ys[j])),
                3,
            )

        # Бусины
        for k in range(len(p)):
            cx, cy = int(xs[k]), int(ys[k])
            if not (
                -bead_r_px <= cx < WIDTH + bead_r_px
                and -bead_r_px <= cy < HEIGHT + bead_r_px
            ):
                continue
            if state['n_chains'] == 1:
                r, g, b = colorsys.hsv_to_rgb(
                    0.95 - 0.65 * (k / max(1, len(p) - 1)),
                    0.72,
                    1.0,
                )
                col = (int(r * 255), int(g * 255), int(b * 255))
            else:
                col = chain_color(int(cid[k]), state['n_chains'])
            pygame.draw.circle(screen, BEAD_OUTLINE, (cx, cy), bead_r_px)
            pygame.draw.circle(screen, col, (cx, cy), inner_r)

        # Спины ПВДФ
        if state['pvdf_on'] and spins is not None and len(spins) == len(p):
            arrow = max(4, int(bead_r_px * PVDF_ARROW_SCALE))
            for j in range(len(p)):
                bx, by = int(xs[j]), int(ys[j])
                r, g, b = colorsys.hsv_to_rgb(
                    (np.arctan2(spins[j, 1], spins[j, 0])
                     / (2 * np.pi) + 0.5) % 1.0,
                    0.9,
                    1.0,
                )
                pygame.draw.line(
                    screen,
                    (int(r * 255), int(g * 255), int(b * 255)),
                    (bx, by),
                    (
                        int(bx + spins[j, 0] * arrow),
                        int(by + spins[j, 1] * arrow),
                    ),
                    2,
                )

        # Подсветка выделенной бусины
        fi = state['cross_link_first']
        if fi is not None and 0 <= fi < len(p):
            pygame.draw.circle(
                screen,
                CL_SEL_COLOR,
                (int(xs[fi]), int(ys[fi])),
                bead_r_px + 4,
                2,
            )

        # Якоря
        for i in state['anchored']:
            pygame.draw.circle(
                screen,
                ANCHOR_COLOR,
                (int(xs[i]), int(ys[i])),
                bead_r_px + 3,
                2,
            )

        # Захваченная бусина
        ti = state['trapped_bead']
        if ti is not None and 0 <= ti < len(p):
            pygame.draw.circle(
                screen,
                TRAP_COLOR,
                (int(xs[ti]), int(ys[ti])),
                bead_r_px + 6,
                2,
            )

        # Границы бокса
        half = BOX_SIZE * 0.5
        x0, y0, _ = world_to_screen(np.array([[-half, -half]]))
        x1, y1, _ = world_to_screen(np.array([[half, half]]))
        pygame.draw.rect(
            screen,
            (35, 40, 55),
            pygame.Rect(
                int(x0[0]),
                int(y0[0]),
                int(x1[0] - x0[0]),
                int(y1[0] - y0[0]),
            ),
            1,
        )

        # Внешние поля
        for src in state['field_sources']:
            sxs, sys_, _ = world_to_screen(
                np.array([[src['x'], src['y']]])
            )
            cx, cy = int(sxs[0]), int(sys_[0])
            rr = int(src['radius'] * scale)
            if rr > 0:
                pygame.draw.circle(
                    screen, (70, 110, 160), (cx, cy), rr, 1
                )
            fx, fy = src['fx'], src['fy']
            norm = max(np.hypot(fx, fy), 1e-9)
            L = min(40, 10 + 6 * norm)
            col = (
                (255, 160, 60) if state['pvdf_on'] else (120, 200, 255)
            )
            pygame.draw.circle(screen, col, (cx, cy), 5, 2)
            pygame.draw.line(
                screen,
                col,
                (cx, cy),
                (int(cx + fx / norm * L), int(cy + fy / norm * L)),
                2,
            )

        # Создаваемое поле
        if state['creating_field'] is not None:
            xs0, ys0, _ = world_to_screen(
                np.array([[
                    state['creating_field']['x0'],
                    state['creating_field']['y0'],
                ]])
            )
            xs1, ys1, _ = world_to_screen(
                np.array([[
                    state['mouse_world'][0],
                    state['mouse_world'][1],
                ]])
            )
            pygame.draw.line(
                screen,
                (255, 230, 100),
                (int(xs0[0]), int(ys0[0])),
                (int(xs1[0]), int(ys1[0])),
                2,
            )
            pygame.draw.circle(
                screen,
                (255, 230, 100),
                (int(xs0[0]), int(ys0[0])),
                4,
            )

    def draw_ui():
        p, v, N = sim['pos'], sim['vel'], len(sim['pos'])

        rgs = []
        for c in range(state['n_chains']):
            chunk = p[
                c * state['n_per_chain']:(c + 1) * state['n_per_chain']
            ]
            center = chunk.mean(axis=0)
            rgs.append(
                np.sqrt(((chunk - center) ** 2).sum(axis=1).mean())
            )
        Rg = float(np.mean(rgs))

        Ree = float(np.mean([
            np.linalg.norm(
                p[(c + 1) * state['n_per_chain'] - 1]
                - p[c * state['n_per_chain']]
            )
            for c in range(state['n_chains'])
        ]))

        vf = v - v.mean(axis=0)
        T_kin = float(np.mean(np.sum(vf * vf, axis=1)) / 2)
        T = state['temperature']

        t_str = (
            f"{T:.2f}" if T < 10 else (f"{T:.1f}" if T < 100 else f"{T:.0f}")
        )
        tk_str = (
            f"{T_kin:.2f}"
            if T_kin < 10
            else (f"{T_kin:.1f}" if T_kin < 100 else f"{T_kin:.0f}")
        )

        hdr_h = int(92 * _ui_scale())
        pygame.draw.rect(screen, UI_BG, (0, 0, WIDTH, hdr_h))
        pygame.draw.line(screen, UI_LINE, (0, hdr_h), (WIDTH, hdr_h), 1)

        screen.blit(
            fonts['h'].render("ПОЛИМЕРНЫЕ ЦЕПИ", True, TEXT_COLOR),
            (16, 8),
        )

        info_line = (
            f"N={N} | цепей: {state['n_chains']} | "
            f"T={t_str} (T_kin={tk_str}) | "
            f"Rg={Rg:.1f} | Ree={Ree:.1f}"
        )
        screen.blit(fonts['s'].render(info_line, True, TEXT_DIM), (16, 38))

        sub_line = (
            f"межцепное: {INTER_MODES[state['inter_mode']][0]} | "
            f"сшивки: {len(state['cross_links'])} | "
            f"якоря: {len(state['anchored'])} | "
            f"полей: {len(state['field_sources'])}"
        )
        screen.blit(fonts['s'].render(sub_line, True, TEXT_DIM), (16, 60))

        if state['pvdf_on']:
            P = state['P_polarization']
            s = fonts['b'].render(
                f"ПВДФ P={P:.2f}",
                True,
                (int(80 + 175 * P), int(220 - 120 * P), int(80 + 60 * P)),
            )
            screen.blit(s, (WIDTH - s.get_width() - 16, 10))

        for rect, label, cb in state['ui_buttons']:
            active = (
                (label == "||" and state['paused'])
                or (label == "P" and state['field_edit_mode'])
                or (label == "V" and state['pvdf_on'])
                or (label == "X" and state['cross_link_mode'])
                or (label == "F" and state['shear_flow'])
                or (label == "G" and state['gravity'])
                or (label == "E" and state['efield'])
                or (label == "?" and state['show_help'])
                or (label == "H" and state['show_help'])
            )
            pygame.draw.rect(
                screen, BTN_ACTIVE if active else BTN_COLOR, rect
            )
            pygame.draw.rect(screen, UI_LINE, rect, 1)
            text = fonts['btn'].render(label, True, TEXT_COLOR)
            screen.blit(
                text,
                (
                    rect.centerx - text.get_width() // 2,
                    rect.centery - text.get_height() // 2,
                ),
            )

        if state['paused']:
            p_txt = fonts['h'].render("|| ПАУЗА", True, (255, 200, 80))
            screen.blit(
                p_txt,
                (WIDTH // 2 - p_txt.get_width() // 2, 120),
            )

        if (
            state['toast_msg']
            and pygame.time.get_ticks() < state['toast_until']
        ):
            s = fonts['b'].render(
                state['toast_msg'], True, (255, 240, 180)
            )
            r = pygame.Rect(
                WIDTH // 2 - s.get_width() // 2 - 12,
                HEIGHT - 200,
                s.get_width() + 24,
                30,
            )
            pygame.draw.rect(screen, UI_BG, r)
            pygame.draw.rect(screen, CL_COLOR, r, 1)
            screen.blit(s, (r.x + 12, r.y + 5))

        if state['show_help']:
            lines = (
                "ФИЗИКА ПОЛИМЕРОВ — мобильная версия",
                "",
                "Тап по бусине — пинцет; кнопки внизу — режимы",
                "|| пауза  R сброс  T+/T- темп.  S сохр.  L загр.  ? справка",
                "P поле  V ПВДФ  X сшивка  Z снять  F сдвиг  G грав.  E поле",
                "I межцепн.  C+/C- цепи  +/- зум  U якоря  D поля",
            )
            pad, lh = 12, int(18 * _ui_scale())
            w = min(WIDTH - 28, int(560 * _ui_scale()))
            h = len(lines) * lh + pad * 2
            x0, y0 = WIDTH - w - 14, int(105 * _ui_scale())
            ov = pygame.Surface((w, h), pygame.SRCALPHA)
            ov.fill((*UI_BG, 245))
            screen.blit(ov, (x0, y0))
            pygame.draw.rect(screen, UI_LINE, (x0, y0, w, h), 1)
            for i, line in enumerate(lines):
                fnt = fonts['help_hdr'] if i == 0 else fonts['help_small']
                color = TEXT_COLOR if i == 0 else (190, 205, 225)
                screen.blit(
                    fnt.render(line, True, color),
                    (x0 + pad, y0 + pad + i * lh),
                )

    def toggle_pause():
        state['paused'] = not state['paused']

    def inc_temp():
        state['temperature'] = min(
            T_MAX,
            state['temperature'] + max(0.1, state['temperature'] * 0.15),
        )

    def dec_temp():
        state['temperature'] = max(
            T_MIN,
            state['temperature'] - max(0.1, state['temperature'] * 0.15),
        )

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
        state['inter_mode'] = (
            state['inter_mode'] + 1
        ) % len(INTER_MODES)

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
        rows = (
            (
                ("||", toggle_pause),
                ("R", reset_simulation),
                ("T+", inc_temp),
                ("T-", dec_temp),
                ("S", lambda: save_state()),
                ("L", load_last),
                ("P", toggle_field_mode),
                ("V", toggle_pvdf),
            ),
            (
                ("F", lambda: toggle_flag('shear_flow')),
                ("G", lambda: toggle_flag('gravity')),
                ("E", lambda: toggle_flag('efield')),
                ("X", toggle_cross),
                ("Z", clear_cross),
                ("C+", add_chain),
                ("C-", remove_chain),
                ("?", toggle_help),
            ),
            (
                ("I", cycle_inter),
                ("+", zoom_in),
                ("-", zoom_out),
                ("U", clear_anchors),
                ("D", clear_fields),
                ("H", toggle_help),
            ),
        )
        for r_idx, row in enumerate(rows):
            bx = gap
            by = HEIGHT - gap - (r_idx + 1) * (btn_h + gap)
            for label, cb in row:
                btns.append((pygame.Rect(bx, by, btn_w, btn_h), label, cb))
                bx += btn_w + gap
        state['ui_buttons'] = btns

    build_ui_buttons()

    dragging = False
    warmup_steps = 80

    def handle_down(px, py):
        nonlocal dragging

        for rect, label, cb in state['ui_buttons']:
            if rect.collidepoint(px, py):
                cb()
                return

        wx, wy = screen_to_world(px, py)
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
                    pair = tuple(sorted((i, j)))
                    exists = any(
                        tuple(sorted(p)) == pair
                        for p in state['cross_links']
                    )
                    if i != j and not exists:
                        state['cross_links'].append([i, j])
                    state['cross_link_first'] = None
        else:
            i = find_bead_at_mouse(wx, wy)
            if i is not None:
                state['trapped_bead'] = i
                dragging = True

    def handle_up():
        nonlocal dragging

        if state['creating_field'] is not None:
            x0 = state['creating_field']['x0']
            y0 = state['creating_field']['y0']
            dx = state['mouse_world'][0] - x0
            dy = state['mouse_world'][1] - y0
            length = float(np.hypot(dx, dy))
            if length > 1.0:
                state['field_sources'].append({
                    'x': float(x0),
                    'y': float(y0),
                    'fx': float(
                        dx / length * FIELD_FORCE_SCALE * min(length, 10.0)
                    ),
                    'fy': float(
                        dy / length * FIELD_FORCE_SCALE * min(length, 10.0)
                    ),
                    'radius': float(
                        max(2.0, min(length, FIELD_DEFAULT_RADIUS * 3))
                    ),
                })
                _toast("Поле добавлено")
            state['creating_field'] = None

        if dragging:
            state['trapped_bead'] = None
            dragging = False

    while True:
        clock.tick(FPS)

        if warmup_steps > 0:
            for _ in range(10):
                sim['pos'], sim['vel'] = integrate(
                    sim['pos'], sim['vel'], state['temperature'], DT
                )
            warmup_steps -= 10

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            elif event.type == pygame.VIDEORESIZE:
                if IS_ANDROID:
                    WIDTH, HEIGHT = screen.get_size()
                else:
                    WIDTH = max(800, event.w)
                    HEIGHT = max(600, event.h)
                    screen = pygame.display.set_mode(
                        (WIDTH, HEIGHT), pygame.RESIZABLE
                    )
                _rebuild_fonts()
                build_ui_buttons()

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_SPACE:
                    toggle_pause()
                elif event.key == pygame.K_r:
                    reset_simulation()
                elif event.key == pygame.K_h:
                    toggle_help()

            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and not IS_ANDROID
            ):
                handle_down(*event.pos)
            elif (
                event.type == pygame.MOUSEMOTION
                and not IS_ANDROID
            ):
                state['mouse_world'] = screen_to_world(*event.pos)
            elif (
                event.type == pygame.MOUSEBUTTONUP
                and not IS_ANDROID
                and event.button == 1
            ):
                handle_up()
            elif event.type == pygame.FINGERDOWN:
                handle_down(
                    int(event.x * WIDTH),
                    int(event.y * HEIGHT),
                )
            elif event.type == pygame.FINGERMOTION:
                state['mouse_world'] = screen_to_world(
                    int(event.x * WIDTH),
                    int(event.y * HEIGHT),
                )
            elif event.type == pygame.FINGERUP:
                handle_up()

        if not state['paused']:
            if state['pvdf_on']:
                update_spins(
                    sim['pos'], state['temperature'], DT * SUBSTEPS
                )
            for _ in range(SUBSTEPS):
                sim['pos'], sim['vel'] = integrate(
                    sim['pos'], sim['vel'], state['temperature'], DT
                )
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
