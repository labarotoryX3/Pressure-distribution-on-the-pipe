import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def fast_decay_conical_stress(x, z, pipe_z=2.4, pipe_r=0.36):
    """Модель конического распределения с быстрым затуханием ядра и четкими

    границами конуса.
    """
    z_eps = np.where(z <= 0, 1e-5, z)
    r = np.sqrt(x**2 + z_eps**2)

    # Угол отклонения от вертикали
    angle = np.abs(np.arctan2(x, z_eps))

    # Конический фильтр: за пределами ~45 градусов давление уходит в ноль
    cone_filter = np.exp(-5.0 * (angle**2))

    # Быстрое экспоненциальное затухание по радиусу для закрытия красной зоны
    radial_decay = np.exp(-1.35 * r)

    sigma = cone_filter * radial_decay

    # --- ПЛАВНОЕ ОБТЕКАНИЕ И ТЕНЬ ТРУБЫ ---
    dist_to_pipe = np.sqrt(x**2 + (z - pipe_z) ** 2)
    dz = z - pipe_z

    if np.any(z > pipe_z):
        shadow_angle = np.cos(np.arctan2(x, np.maximum(0.001, dz))) ** 2
        decay = np.exp(-(dist_to_pipe - pipe_r) / 0.6)
        shadow_factor = 1.0 - 0.7 * shadow_angle * decay
        sigma = np.where(dz > 0, sigma * shadow_factor, sigma)

    # Вырезаем тело трубы
    sigma = np.where(dist_to_pipe <= pipe_r, np.nan, sigma)

    return sigma


# --- НАСТРОЙКИ СЕТКИ И ГЕОМЕТРИИ ---
pipe_depth = 2.4
pipe_radius = 0.36

x_coord = np.linspace(-3, 3, 800)
z_coord = np.linspace(0, 5, 800)
X, Z = np.meshgrid(x_coord, z_coord)

Z_stress = fast_decay_conical_stress(
    X, Z, pipe_z=pipe_depth, pipe_r=pipe_radius
)
Z_stress = Z_stress * 1.6  # Масштабирование под уровни шкалы
Z_stress = np.clip(Z_stress, 0, 1.0)

# --- ЦВЕТОВАЯ ПАЛИТРА С ФИОЛЕТОВЫМ ФОНОМ ---
colors = [
    "#4B0082",  # 0.000 - 0.005  (Индиго / Фиолетовый — среда без напряжения)
    "#1e4bc4",  # 0.005 - 0.01   (Темно-синий)
    "#5097f4",  # 0.01  - 0.02   (Сине-голубой)
    "#82ccd4",  # 0.02  - 0.05   (Светло-голубой)
    "#9ecc74",  # 0.05  - 0.10   (Зеленый)
    "#fceca4",  # 0.10  - 0.20   (Желтый)
    "#f48c34",  # 0.20  - 0.50   (Оранжевый)
    "#c42414",  # 0.50  - 1.00   (Красный купол)
]
# Добавляем уровень 0.000 в начало, чтобы фиолетовый цвет покрыл всё ненапряженное пространство
levels = [0.000, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]

cmap = mcolors.ListedColormap(colors)
norm = mcolors.BoundaryNorm(levels, cmap.N)

# --- ПОСТРОЕНИЕ ГРАФИКА ---
plt.figure(figsize=(9, 8.5))

# Цветовые поля
contour_filled = plt.contourf(
    X, Z, Z_stress, levels=levels, cmap=cmap, norm=norm, extend="max"
)

# Тонкие изолинии (на фиолетовом фоне сделаем их чуть заметнее)
contour_lines = plt.contour(
    X, Z, Z_stress, levels=levels, colors="black", linewidths=0.5, alpha=0.4
)
plt.clabel(contour_lines, inline=True, fmt="%.3f", fontsize=8)

# --- РИСУЕМ ТРУБУ ---
pipe_circle = plt.Circle(
    (0, pipe_depth),
    pipe_radius,
    facecolor="#d8d8d8",
    edgecolor="#505050",
    linewidth=2,
    zorder=5,
)
plt.gca().add_patch(pipe_circle)

pipe_inner = plt.Circle(
    (0, pipe_depth),
    pipe_radius * 0.82,
    facecolor="#ececec",
    edgecolor="#a0a0a0",
    linewidth=1,
    zorder=6,
)
plt.gca().add_patch(pipe_inner)

# Линия земли и источник
plt.axhline(0, color="#5c3a21", linewidth=3, zorder=4)
plt.plot(0, 0, marker="v", color="black", markersize=12, zorder=10)
plt.text(0, -0.15, "Точечный источник (P₀)", ha="center", weight="bold")

# Стрелка-указатель
plt.annotate(
    "Горизонтальная труба",
    xy=(0.28, pipe_depth + 0.1),
    xytext=(1.4, pipe_depth + 0.4),
    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1),
    fontsize=10,
    weight="bold",
)

# --- ОФОРМЛЕНИЕ ---
plt.gca().invert_yaxis()
plt.title(
    "Коническое распределение давлений с фиолетовой зоной покоя",
    fontsize=12,
    pad=20,
)
plt.xlabel("Удаление от оси источника")
plt.ylabel("Глубина заложения")

cbar = plt.colorbar(contour_filled, ticks=levels)
cbar.set_label("Относительное давление p/P₀")

plt.xlim(-3, 3)
plt.ylim(5, -0.4)
plt.tight_layout()

plt.show()



