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
