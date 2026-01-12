import os
import ast
import matplotlib.pyplot as plt


def plot_training_history(history_path, save_dir="./results/picture"):

    if not os.path.exists(history_path):
        raise FileNotFoundError(f"History file not found: {history_path}")


    with open(history_path, 'r') as file:
        history = ast.literal_eval(file.read())


    if not all(key in history for key in ['train_loss', 'train_acc', 'test_loss', 'test_acc']):
        raise ValueError("History file is missing required keys: 'train_loss', 'train_acc', 'test_loss', 'test_acc'")


    train_loss = history['train_loss']
    train_acc = history['train_acc']
    test_loss = history['test_loss']
    test_acc = history['test_acc']

    epochs = range(1, len(train_loss) + 1)


    if not os.path.exists(save_dir):
        os.makedirs(save_dir)


    plt.figure()
    plt.plot(epochs, train_loss, label='Train Loss', marker='o')
    plt.plot(epochs, test_loss, label='Test Loss', marker='o')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.show()


    plt.figure()
    plt.plot(epochs, train_acc, label='Train Accuracy', marker='o')
    plt.plot(epochs, test_acc, label='Test Accuracy', marker='o')
    plt.title('Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "accuracy_curve.png"))
    plt.show()



if __name__ == "__main__":

    history_path = "./results/history.txt"
    plot_training_history(history_path, save_dir="./results/picture")
