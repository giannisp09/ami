from ami.models.v_jepa.visual_encoder import VJEPAEncoder
from ami.models.v_jepa.predictor import VJEPAPredictor
from ami.models.v_jepa.utils import MaskGenerator
from torch.utils.data import DataLoader
from ami.models.v_jepa.utils import get_3d_coordinates, get_block_indices, apply_mask
import torch
import torch.nn as nn
import torch.optim as optim
# cehck for gpu/ check for mps as well if available
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

class VJEPATrainer:
    def __init__(self, encoder, predictor, mask_generator, train_config):
        self.encoder = encoder
        self.teacher_encoder = encoder
        self.predictor = predictor
        self.mask_generator = mask_generator
        self.train_config = train_config
        self.optimizer = optim.AdamW(self.encoder.parameters(), lr=self.train_config['learning_rate'], weight_decay=self.train_config['weight_decay'])
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.train_config['num_epochs'])




    def fit(self, train_dataset, val_dataset):
        train_loader = DataLoader(train_dataset, batch_size=self.train_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.train_config['batch_size'], shuffle=False)

        # move model to device
        self.encoder.to(device)
        self.predictor.to(device)
        self.teacher_encoder.to(device)
        

        for epoch in range(self.train_config['num_epochs']):
            print(f"Epoch {epoch+1}/{self.train_config['num_epochs']}")
            self.train_epoch(train_loader)
            self.val_epoch(val_loader)
        self.save_model()
        self.save_checkpoint()
        return self

    def train_epoch(self, train_loader):
        self.encoder.train()
        self.predictor.train()
        self.teacher_encoder.eval()
        self.optimizer.zero_grad()
        for batch in train_loader:
            self.train_step(batch)
            self.val_step(batch)
        

    def val_epoch(self, val_loader):
        self.encoder.eval()
        self.predictor.eval()
        for batch in val_loader:
            self.val_step(batch)

    def train_step(self, batch):
        print(f"Training step: {batch.shape}")
        coords = get_3d_coordinates(5, 8, 8)

        target_mask = self.mask_generator.generate(coords, batch.shape[0])
        context_ids = torch.where(~target_mask)[0]
        target_ids = torch.where(target_mask)[0]

        x_context = self.encoder(batch)
        x_context = x_context[:, context_ids, :]
        x_target = self.encoder(batch)
        x_target = x_target[:, target_ids, :]
        
        x_pred = self.predictor(x_context, context_ids, target_ids)

        loss = nn.functional.mse_loss(x_pred, x_target)
        loss.backward()

        print(f"Loss: {loss.item()}")
        self.optimizer.step()
        self.scheduler.step()

        pass

    def val_step(self, batch):
        pass
    

if __name__ == "__main__":
    # load dataset from ami/data/dataset.py
    from ami.data.dataset import MovingMNISTDataset
    train_dataset = MovingMNISTDataset(root='./data', split='train', sequence_length=10, img_size=64)
    val_dataset = MovingMNISTDataset(root='./data', split='val', sequence_length=10, img_size=64)
    sample = train_dataset[0]
    print(f"Dataset sequence shape: {sample.shape}")

    # Test visual encoder with a batch from the dataset
    encoder = VJEPAEncoder(img_size=64, num_frames=10, in_chans=1)
    predictor = VJEPAPredictor(img_size=64, num_frames=10, )

    train_config = {
        'batch_size': 128,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 0.0001,
        'optimizer': 'Adam',
        'scheduler': 'CosineAnnealingLR',
        'num_workers': 4,
    }

    mask_generator = MaskGenerator()

    
    trainer = VJEPATrainer(encoder, predictor, mask_generator, train_config)
    trainer.fit(train_dataset, val_dataset)
