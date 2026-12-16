"""Конфигурация проекта: пути, гиперпараметры и константы.

Блоки:
    * общие настройки (seed, устройство, пути);
    * задача 1 (MNIST): нормировка, батчи, оптимизатор, число эпох, аугментации;
    * задача 2 (PINN): параметры уравнения теплопроводности, число точек,
      настройки L-BFGS и сетка перебираемых архитектур.

Переключатели ``OPTIMIZER`` и ``USE_AUGMENTATION`` определяют, в какую
подпапку ``results/`` попадут результаты (см. ``utils.result_path``).
"""
import torch

#  Общие настройки
SEED = 42                    # seed для воспроизводимости
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_PATH = 'mnist/'         # куда torchvision скачивает MNIST
MY_DIGITS_DIR = 'test/'      # папка с нарисованными цифрами (имя файла: <цифра>_<номер>.png)
RESULTS_DIR = 'results/'     # графики и веса моделей

#  Задача 1: MNIST
MNIST_MEAN = 0.1307          # среднее значение пикселя по MNIST (для нормировки)
MNIST_STD = 0.3081           # стандартное отклонение пикселя по MNIST (для нормировки)

TRAIN_BATCH_SIZE = 256       # размер батча при обучении
TEST_BATCH_SIZE = 1000       # размер батча при тестировании
LEARNING_RATE = 0.001        # скорость обучения по умолчанию
NUM_EPOCHS = 15              # количество эпох
OPTIMIZER = 'adam'           # 'adam' | 'adamw' | 'rmsprop' | 'sgd' | 'sgd_momentum'
LEARNING_RATES = {           # у каждого оптимизатора свой разумный lr
    'adam': 0.001,
    'adamw': 0.001,
    'rmsprop': 0.001,
    'sgd': 0.05,
    'sgd_momentum': 0.01,
}
USE_AUGMENTATION = True      # использовать ли аугментации (albumentations) при обучении

#  Задача 2: PINN для уравнения теплопроводности
PINN_T_END = 0.15            # u_t = u_xx, x in (0, 1), t in (0, 0.15]
PINN_N_F = 5000              # точки коллокации N_f для невязки уравнения (Latin Hypercube, один раз)
PINN_N_0 = 100               # данные по начальному условию u(x, 0) = sin(pi x)
PINN_N_B = 100               # точки по времени для граничных условий u_x(0, t) = u_x(1, t) = 0
PINN_LBFGS_STEPS = 100       # число шагов optimizer.step(); в каждом до PINN_LBFGS_ITERS итераций L-BFGS
PINN_LBFGS_ITERS = 20
PINN_DEPTHS = [2, 4, 6]      # число скрытых слоёв (как в таблице 2 статьи)
PINN_WIDTHS = [10, 20, 40]   # число нейронов в слое
PINN_PLOT_TIMES = [0.0, 0.005, 0.01, 0.03, 0.06, 0.10, 0.15]   # моменты времени для графиков решения
