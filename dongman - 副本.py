import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.nn.utils import spectral_norm
BATCH_SIZE = 64
IMAGE_SIZE = 256
NC = 3
NZ = 100
LR = 0.0002
BETA1 = 0.5
NUM_EPOCHS = 100            # 如果想跑完全部流程，建议设为 300 左右
DATA_PATH = 'd:/神经网络大作业/动漫/dataset'
OUT_PATH = './generated_images'

# --- 生成器 Generator ---
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.linear = nn.Sequential(
            nn.Linear(NZ, 1024 * 4 * 4),
            nn.BatchNorm1d(1024 * 4 * 4),
            nn.ReLU(True)
        )
        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, 5, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 5, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 5, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 5, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 5, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, NC, 5, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.linear(z)
        x = x.view(-1, 1024, 4, 4)
        return self.conv_blocks(x)

# --- 判别器 Discriminator ---
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        # 使用谱归一化 (Spectral Norm) 稳定训练
        self.main = nn.Sequential(
            spectral_norm(nn.Conv2d(NC, 64, 5, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 5, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, 5, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 512, 5, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(512, 1024, 5, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(1024, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.main(x)
        features = self.avgpool(features)
        features = features.view(features.size(0), -1)
        return self.classifier(features)

def weights_init(m):
    classname = m.__class__.__name__
    if 'Conv' in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif 'BatchNorm' in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

if __name__ == '__main__':
    print("程序正在启动... (首次启动多进程可能需要 10-20 秒，请耐心等待)")
    
    # 1. 环境准备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用设备: {device}")  # 确认一下是不是 cuda
    os.makedirs(OUT_PATH, exist_ok=True)
    
    # 2. 数据加载
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    dataset = datasets.ImageFolder(root=DATA_PATH, transform=transform)
    
    #  num_workers=4 开启4个进程加速读取
    # persistent_workers=True 可以减少每个 Epoch 重新启动进程的开销
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                            num_workers=4, persistent_workers=True)
    
    print(f"检测到 {len(dataset)} 张图片。")
    print("开始训练...")

    # 3. 初始化模型
    netG = Generator().to(device)
    netD = Discriminator().to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    # 4. 优化器
    criterion = nn.BCELoss()
    optimizerG = optim.Adam(netG.parameters(), lr=LR, betas=(BETA1, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=LR, betas=(BETA1, 0.999))
    
    fixed_noise = torch.randn(64, NZ, device=device)
    global_step = 0

    # 5. 训练循环
    for epoch in range(NUM_EPOCHS):
        for i, data in enumerate(dataloader, 0):
            # ---------------------
            #  (1) 训练判别器 D
            # ---------------------
            netD.zero_grad()
            real_imgs = data[0].to(device)
            b_size = real_imgs.size(0)
            
            # Label Smoothing: 真实标签设为 0.9
            label = torch.full((b_size,), 0.9, dtype=torch.float, device=device)
            
            output = netD(real_imgs).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            
            # 生成假图片
            noise = torch.randn(b_size, NZ, device=device)
            fake_imgs = netG(noise)
            label.fill_(0.0)
            
            output = netD(fake_imgs.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            # ---------------------
            #  (2) 训练生成器 G
            # ---------------------
            netG.zero_grad()
            label.fill_(1.0)  # 生成器希望骗过判别器
            
            output = netD(fake_imgs).view(-1)
            errG = criterion(output, label)
            errG.backward()
            optimizerG.step()

            global_step += 1
            
            # 打印进度 (每 50 步)
            if i % 50 == 0:
                print(f'[{epoch}/{NUM_EPOCHS}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}')

            # 保存图片 (每 1000 步)
            if global_step % 1000 == 0:
                with torch.no_grad():
                    fake = netG(fixed_noise).detach().cpu()
                vutils.save_image(fake, f'{OUT_PATH}/step_{global_step}.png', normalize=True)
                print(f'--> 步骤 {global_step} 图像已保存到 {OUT_PATH}')
                
                # 可选：保存模型权重 (防止中途断电白跑)
                # torch.save(netG.state_dict(), f'{OUT_PATH}/netG.pth')

    print("训练完成！")