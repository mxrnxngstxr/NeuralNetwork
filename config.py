# пути, гиперпараметры, константы.
import torch

SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_PATH = 'mnist/'         # путь к mnist
MY_DIGITS_DIR = 'test/'      # путь к нарисованным картинкам;
RESULTS_DIR = 'results/'     # графики и веса

MNIST_MEAN = 0.1307          # среднее арифметическое (нормировка)
MNIST_STD = 0.3081           # сигма (среднеквадратичное отклонение) (нормировка)

TRAIN_BATCH_SIZE = 256       # размер одного батча для обучения (количество картинок за раз)
TEST_BATCH_SIZE = 1000       # размер одного батча для теста (количество картинок за раз)
LEARNING_RATE = 0.001        # на сколько сдвигать веса за 1 итерацию (скорость обучения)
NUM_EPOCHS =  30              # количество эпох
OPTIMIZER = 'adam'           # 'adam' | 'adamw' | 'rmsprop' | 'sgd' | 'sgd_momentum'
LEARNING_RATES = {           # у каждого оптимизатора свой разумный lr
    'adam': 0.001,
    'adamw': 0.001,
    'rmsprop': 0.001,
    'sgd': 0.05,
    'sgd_momentum': 0.01,
}
USE_AUGMENTATION = True      # использовать ли аугментации

# ---------- Задача 2: PINN для уравнения теплопроводности (Raissi, Perdikaris, Karniadakis, 2017) ----------
PINN_T_END = 0.15            # u_t = u_xx, x in (0, 1), t in (0, 0.15]
PINN_N_F = 5000              # точки коллокации N_f для невязки уравнения (Latin Hypercube, один раз)
PINN_N_0 = 100               # данные по начальному условию u(x, 0) = sin(pi x)
PINN_N_B = 100               # точки по времени для граничных условий u_x(0, t) = u_x(1, t) = 0
PINN_LBFGS_STEPS = 100       # число шагов optimizer.step(); в каждом до PINN_LBFGS_ITERS итераций L-BFGS
PINN_LBFGS_ITERS = 20
PINN_DEPTHS = [2, 4, 6]      # число скрытых слоёв (как в таблице 2 статьи)
PINN_WIDTHS = [10, 20, 40]   # число нейронов в слое
PINN_PLOT_TIMES = [0.0, 0.005, 0.01, 0.03, 0.06, 0.10, 0.15]   # моменты времени для графиков решения
