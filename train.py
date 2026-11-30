import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'libs'))
import torch
from data import get_data_loaders, get_dataset_stats
from models import CustomCNN, ResNetTransferLearning, CNNWithResidual
from trainer import train_model, test_model
from utils import (
    save_training_history,
    plot_training_curves,
    plot_confusion_matrix,
    generate_classification_report,
    set_seed,
    CLASSES
)


def main():
    set_seed(42)
    
    data_dir = 'train/images'
    save_dir = 'results'

    config = {
        'batch_size': 32,
        'epochs': 10,  # 改成你想要的轮数，比如10、15、20
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'patience': 5,  # 也可以减少耐心值，让早停更快触发
        'save_dir': save_dir
    }
    
    print("Loading dataset...")
    stats = get_dataset_stats(data_dir)
    print("Dataset statistics:")
    for cls, count in stats.items():
        print(f"  {cls}: {count} images")
    
    train_loader, val_loader, test_loader = get_data_loaders(
        data_dir,
        batch_size=config['batch_size'],
        augment=True
    )
    
    print(f"\nTrain samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    models_to_train = [
        ('CustomCNN', CustomCNN(num_classes=6, dropout_rate=0.5)),
        ('ResNetTransferLearning', ResNetTransferLearning(num_classes=6, freeze_layers=True)),
        ('CNNWithResidual', CNNWithResidual(num_classes=6, dropout_rate=0.5))
    ]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for model_name, model in models_to_train:
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print(f"{'='*60}")
        
        model_save_dir = os.path.join(save_dir, model_name)
        os.makedirs(model_save_dir, exist_ok=True)
        config['save_dir'] = model_save_dir
        
        model, history = train_model(model, train_loader, val_loader, config)
        
        save_training_history(history, os.path.join(model_save_dir, 'history.json'))
        plot_training_curves(history, model_name, model_save_dir)
        
        test_acc, y_true, y_pred = test_model(model, test_loader, device)
        print(f"\n{model_name} Test Accuracy: {test_acc:.4f}")
        
        plot_confusion_matrix(y_true, y_pred, model_name, model_save_dir)
        report = generate_classification_report(y_true, y_pred, model_name, model_save_dir)
        print("\nClassification Report:")
        print(report)
        
        torch.save(model.state_dict(), os.path.join(model_save_dir, f'{model_name}_final.pth'))
        print(f"\nModel saved to {model_save_dir}")


if __name__ == '__main__':
    main()