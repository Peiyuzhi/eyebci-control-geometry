"""Generate known-truth EEG, ocular and task signals for the simulation grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.thresholds import value


N_CHANNELS = 32
FS = 128.0
N_EPOCHS = 240
EPOCH_SECONDS = 3.0
N_SESSIONS = 4
N_BRAIN_SOURCES = 12
N_TASK_SOURCES = 2
HALF_WINDOW_S = value("half_window_s")
GUARD_S = value("guard_s")
BLINK_HALF_WIDTH_S = 0.15
EYE_CENTER = (0.0, 0.85)
EYE_WIDTH = 0.45
BRAIN_BLOB_WIDTH = 0.40
SENSOR_NOISE_SD = 1.0
EOG_BRAIN_LEAKAGE = 0.15  # kappa，v1.2a 固定
EOG_NOISE_SD = 0.10
TASK_FREQ_HZ = 10.0
TASK_CLASS_GAIN = (1.0, 1.7)


def channel_layout(n_channels: int = N_CHANNELS) -> np.ndarray:
    """确定性 2-D 头皮圆盘布局（不随 seed 变）。``+y`` 为前方。

    用 sunflower（黄金角）排布，保证 32 个点在圆盘上均匀铺开且完全可复现。
    """
    if n_channels < 2:
        raise ValueError("n_channels must be at least two")
    index = np.arange(n_channels, dtype=np.float64)
    radius = np.sqrt((index + 0.5) / n_channels)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    angle = index * golden_angle
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))


def _gaussian_field(positions: np.ndarray, center, width: float) -> np.ndarray:
    """圆盘上的高斯空间型，归一化为单位范数。"""
    offset = positions - np.asarray(center, dtype=np.float64)
    field = np.exp(-0.5 * np.sum(offset**2, axis=1) / width**2)
    norm = float(np.linalg.norm(field))
    if norm <= 0.0:
        raise ValueError("degenerate spatial pattern")
    return field / norm


@dataclass(frozen=True)
class MechanismTruth:
    """一格（一个 seed × 一组因子）的完整真值。"""

    observed: np.ndarray  # (n_epochs, n_ch, n_times) X = B + O + N
    brain: np.ndarray  # (n_epochs, n_ch, n_times) B
    ocular: np.ndarray  # (n_epochs, n_ch, n_times) O
    eog: np.ndarray  # (n_epochs, n_times) 单通道 privileged EOG
    ocular_source: np.ndarray  # (n_epochs, n_times) s_oc（已含增益）
    y_task: np.ndarray  # (n_epochs,)
    y_ocular: np.ndarray  # (n_epochs,) 真值：该 epoch 是否含眼动事件
    groups: np.ndarray  # (n_epochs,) grouped CV 分组 = session
    session_ids: np.ndarray  # (n_epochs,) 经验零循环移位的 session
    event_times: np.ndarray  # (n_events,) 真值事件中心，单位秒（全局时间轴）
    task_windows: np.ndarray  # (n_epochs, 2) 每 epoch 的 [start, stop] 秒
    ocular_pattern: np.ndarray  # (n_ch,) a_oc，单位范数
    fs: float
    realized_duty_cycle: float
    factors: dict


def _place_events(
    rng: np.random.Generator,
    y_task: np.ndarray,
    occupancy: float,
    association: float,
) -> np.ndarray:
    """按类别调制的 Poisson 率在每个 epoch 内放置事件中心（全局秒）。"""
    base_rate = occupancy * EPOCH_SECONDS / (2.0 * HALF_WINDOW_S)
    centers: list[float] = []
    for epoch_index, label in enumerate(y_task):
        modulation = 1.0 + association if label == 1 else 1.0 - association
        count = int(rng.poisson(base_rate * modulation))
        if count == 0:
            continue
        start = epoch_index * EPOCH_SECONDS
        # 内缩 half window，保证事件的 ±0.2 s 覆盖窗完整落在本 epoch 内。
        centers.extend(
            rng.uniform(
                start + HALF_WINDOW_S, start + EPOCH_SECONDS - HALF_WINDOW_S, count
            )
        )
    return np.sort(np.asarray(centers, dtype=np.float64))


def _coverage_mask(event_times: np.ndarray, time_axis: np.ndarray) -> np.ndarray:
    """距任一事件中心 <= HALF_WINDOW_S 的时间样本掩码。"""
    mask = np.zeros(len(time_axis), dtype=bool)
    for center in event_times:
        mask |= np.abs(time_axis - center) <= HALF_WINDOW_S
    return mask


def simulate(
    *,
    seed: int,
    occupancy: float,
    sd_ratio: float,
    association: float,
) -> MechanismTruth:
    """生成一格数据。同 seed 下脑源/标签/噪声跨格逐位一致。"""
    if not 0.0 < occupancy < 1.0:
        raise ValueError("occupancy must lie in (0, 1)")
    if sd_ratio <= 0.0:
        raise ValueError("sd_ratio must be positive")
    if not 0.0 <= association < 1.0:
        raise ValueError("association must lie in [0, 1)")

    n_times = int(round(EPOCH_SECONDS * FS))
    positions = channel_layout()

    # --- seed 决定、跨格共享的部分：两条独立流，事件流单独分叉 ---
    shared = np.random.default_rng(seed)

    y_task = np.concatenate(
        [
            np.zeros(N_EPOCHS // 2, dtype=np.int64),
            np.ones(N_EPOCHS - N_EPOCHS // 2, dtype=np.int64),
        ]
    )
    shared.shuffle(y_task)

    epochs_per_session = N_EPOCHS // N_SESSIONS
    session_ids = np.repeat(np.arange(N_SESSIONS), epochs_per_session)

    # 脑源空间型：2 个任务源限制在后半部（y < 0），10 个背景源不受限。
    task_centers = np.column_stack(
        (
            shared.uniform(-0.7, 0.7, N_TASK_SOURCES),
            shared.uniform(-0.9, -0.1, N_TASK_SOURCES),
        )
    )
    background_centers = np.column_stack(
        (
            shared.uniform(-0.9, 0.9, N_BRAIN_SOURCES - N_TASK_SOURCES),
            shared.uniform(-0.9, 0.9, N_BRAIN_SOURCES - N_TASK_SOURCES),
        )
    )
    brain_centers = np.vstack((task_centers, background_centers))
    a_brain = np.column_stack(
        [
            _gaussian_field(positions, center, BRAIN_BLOB_WIDTH)
            for center in brain_centers
        ]
    )

    # 脑源时程
    time_in_epoch = np.arange(n_times) / FS
    s_brain = np.empty((N_BRAIN_SOURCES, N_EPOCHS, n_times), dtype=np.float64)
    for source in range(N_TASK_SOURCES):
        for epoch in range(N_EPOCHS):
            gain = TASK_CLASS_GAIN[int(y_task[epoch])]
            phase = shared.uniform(0.0, 2.0 * np.pi)
            s_brain[source, epoch] = gain * np.sin(
                2.0 * np.pi * TASK_FREQ_HZ * time_in_epoch + phase
            ) + 0.3 * shared.standard_normal(n_times)
    for source in range(N_TASK_SOURCES, N_BRAIN_SOURCES):
        s_brain[source] = shared.standard_normal((N_EPOCHS, n_times))

    brain = np.einsum("cs,sit->ict", a_brain, s_brain)
    sensor_noise = SENSOR_NOISE_SD * shared.standard_normal(
        (N_EPOCHS, N_CHANNELS, n_times)
    )

    # --- 随格变化的部分：事件流从 seed 机械派生，保证同格可复现、跨格独立 ---
    # 只由 occupancy 与 association 派生：sd_ratio 是纯幅度因子，不得改变事件实现，
    # 否则 r 轴会被事件数抽样噪声混淆。
    event_rng = np.random.default_rng(
        seed
        + 1_000 * int(round(occupancy * 100))
        + 100_000 * int(round(association * 100))
    )
    event_times = _place_events(event_rng, y_task, occupancy, association)
    if len(event_times) < 2:
        raise ValueError("cell produced fewer than two ocular events")

    global_time = (
        np.arange(N_EPOCHS)[:, None] * EPOCH_SECONDS + time_in_epoch[None, :]
    ).reshape(-1)
    coverage = _coverage_mask(event_times, global_time)
    realized_duty = float(coverage.mean())

    # 眼动时程：每个事件一个高斯瞬态（未定标）
    sigma = BLINK_HALF_WIDTH_S / np.sqrt(2.0 * np.log(2.0))  # 半高全宽的一半 = 0.15 s
    s_ocular_flat = np.zeros(len(global_time), dtype=np.float64)
    for center in event_times:
        near = np.abs(global_time - center) <= 5.0 * sigma
        s_ocular_flat[near] += np.exp(
            -0.5 * ((global_time[near] - center) / sigma) ** 2
        )

    a_ocular = _gaussian_field(positions, EYE_CENTER, EYE_WIDTH)
    dominant = int(np.argmax(np.abs(a_ocular)))

    # 按 sd_ratio 反解增益：眼动主导通道上，事件区间的眼动 SD / 全段背景 SD = r
    background_channel = (brain + sensor_noise)[:, dominant, :].reshape(-1)
    background_sd = float(np.std(background_channel))
    ocular_channel_unit = a_ocular[dominant] * s_ocular_flat
    ocular_sd_unit = float(np.std(ocular_channel_unit[coverage]))
    if ocular_sd_unit <= 0.0:
        raise ValueError("ocular source has zero variance inside covered samples")
    gain = sd_ratio * background_sd / ocular_sd_unit

    s_ocular_flat = gain * s_ocular_flat
    ocular = np.einsum("c,it->ict", a_ocular, s_ocular_flat.reshape(N_EPOCHS, n_times))
    observed = brain + ocular + sensor_noise

    # privileged EOG：眼动源 + kappa * 额区脑混合 + 独立噪声（v1.2a）
    frontal_pattern = _gaussian_field(positions, EYE_CENTER, EYE_WIDTH)
    frontal_brain = np.einsum("c,ict->it", frontal_pattern, brain)
    eog = (
        s_ocular_flat.reshape(N_EPOCHS, n_times)
        + EOG_BRAIN_LEAKAGE * frontal_brain
        + EOG_NOISE_SD * event_rng.standard_normal((N_EPOCHS, n_times))
    )

    # 真值 epoch 标签：该 epoch 内是否落有事件中心
    epoch_of_event = np.floor(event_times / EPOCH_SECONDS).astype(int)
    y_ocular = np.zeros(N_EPOCHS, dtype=np.int64)
    y_ocular[np.clip(epoch_of_event, 0, N_EPOCHS - 1)] = 1

    task_windows = np.column_stack(
        (
            np.arange(N_EPOCHS) * EPOCH_SECONDS,
            np.arange(N_EPOCHS) * EPOCH_SECONDS + EPOCH_SECONDS,
        )
    )

    return MechanismTruth(
        observed=observed,
        brain=brain,
        ocular=ocular,
        eog=eog,
        ocular_source=s_ocular_flat.reshape(N_EPOCHS, n_times),
        y_task=y_task,
        y_ocular=y_ocular,
        groups=session_ids.copy(),
        session_ids=session_ids,
        event_times=event_times,
        task_windows=task_windows,
        ocular_pattern=a_ocular,
        fs=FS,
        realized_duty_cycle=realized_duty,
        factors={
            "occupancy": float(occupancy),
            "sd_ratio": float(sd_ratio),
            "association": float(association),
            "seed": int(seed),
            "n_events": int(len(event_times)),
            "ocular_gain": float(gain),
            "dominant_channel": dominant,
            "positive_epoch_rate": float(y_ocular.mean()),
        },
    )
