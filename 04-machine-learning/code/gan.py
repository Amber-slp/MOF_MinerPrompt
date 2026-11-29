# -*- coding: utf-8 -*-
"""Original conditional GAN, portable CPU implementation.

Same four user functions, with cloned/restored best checkpoints and audit fields.
Original executable patience28/check50 retained; first non-improving check stops.
Boundary exclusion is applied to source rows by caller. No guarantee of physical
conductivity for generated descriptor vectors. Numerical bounds are train-only.
"""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[_key]='1'
import contextlib,io
import numpy as np
import torch
from torch import nn,optim
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)

class Generator(nn.Module):
    def __init__(self, noise_dim, output_dim, hidden_dim=128):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


# ==================== 平衡版CGAN训练（带早停机制）====================
def train_cgan_balanced(X_train, y_train, n_classes, epochs=3000, batch_size=16, noise_dim=100,
                        patience=300, min_delta=0.001):
    """
    平衡判别器和生成器的CGAN训练，带早停机制
    """
    device = torch.device('cpu')
    print(f"使用设备: {device}\n")

    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    feature_dim = X_scaled.shape[1]

    # 初始化模型
    generator = Generator(noise_dim + n_classes, feature_dim, hidden_dim=256).to(device)
    discriminator = Discriminator(feature_dim + n_classes, hidden_dim=128).to(device)

    # 优化器
    g_optimizer = optim.Adam(generator.parameters(), lr=0.0001, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=0.000025, betas=(0.5, 0.999))

    criterion = nn.BCELoss()

    # 转换为tensor
    X_tensor = torch.FloatTensor(X_scaled).to(device)
    y_tensor = torch.LongTensor(y_train).to(device)

    # 标签平滑和噪声
    real_label_range = (0.8, 1.0)
    fake_label_range = (0.0, 0.2)

    print("开始训练平衡版CGAN (带早停机制)...")
    g_losses = []
    d_losses = []

    # 早停相关变量
    best_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_generator_state = None
    loss_history = []

    for epoch in range(epochs):
        # 随机选择batch
        idx = np.random.randint(0, X_scaled.shape[0], min(batch_size, X_scaled.shape[0]))
        real_data = X_tensor[idx]
        real_labels = y_tensor[idx]
        current_batch_size = len(idx)

        # One-hot编码标签
        real_labels_onehot = torch.zeros(current_batch_size, n_classes).to(device)
        real_labels_onehot.scatter_(1, real_labels.unsqueeze(1), 1)

        # ========== 训练判别器 ==========
        d_optimizer.zero_grad()

        # 真实数据
        real_label_value = torch.FloatTensor(current_batch_size, 1).uniform_(*real_label_range).to(device)
        real_input = torch.cat([real_data, real_labels_onehot], dim=1)
        real_output = discriminator(real_input)
        d_real_loss = criterion(real_output, real_label_value)

        # 生成假数据
        noise = torch.randn(current_batch_size, noise_dim).to(device)
        fake_labels = torch.randint(0, n_classes, (current_batch_size,)).to(device)
        fake_labels_onehot = torch.zeros(current_batch_size, n_classes).to(device)
        fake_labels_onehot.scatter_(1, fake_labels.unsqueeze(1), 1)

        gen_input = torch.cat([noise, fake_labels_onehot], dim=1)
        fake_data = generator(gen_input)

        # 假数据
        fake_label_value = torch.FloatTensor(current_batch_size, 1).uniform_(*fake_label_range).to(device)
        fake_input = torch.cat([fake_data.detach(), fake_labels_onehot], dim=1)
        fake_output = discriminator(fake_input)
        d_fake_loss = criterion(fake_output, fake_label_value)

        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
        d_optimizer.step()

        # ========== 训练生成器 ==========
        for _ in range(2):
            g_optimizer.zero_grad()

            noise = torch.randn(current_batch_size, noise_dim).to(device)
            fake_labels = torch.randint(0, n_classes, (current_batch_size,)).to(device)
            fake_labels_onehot = torch.zeros(current_batch_size, n_classes).to(device)
            fake_labels_onehot.scatter_(1, fake_labels.unsqueeze(1), 1)

            gen_input = torch.cat([noise, fake_labels_onehot], dim=1)
            fake_data = generator(gen_input)
            fake_input = torch.cat([fake_data, fake_labels_onehot], dim=1)
            fake_output = discriminator(fake_input)

            g_loss = criterion(fake_output, torch.ones(current_batch_size, 1).to(device))
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            g_optimizer.step()

        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())

        # ========== 早停机制 ==========
        if (epoch + 1) % 50 == 0:
            avg_g_loss = np.mean(g_losses[-50:])
            avg_d_loss = np.mean(d_losses[-50:])

            combined_loss = avg_g_loss + avg_d_loss + abs(avg_g_loss - avg_d_loss)
            loss_history.append(combined_loss)

            if combined_loss < best_loss - min_delta:
                best_loss = combined_loss
                best_epoch = epoch + 1
                patience_counter = 0
                best_generator_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
                print(f"Epoch [{epoch + 1}/{epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f} ✓ 改善")
            else:
                patience_counter += 50
                print(
                    f"Epoch [{epoch + 1}/{epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f} (无改善: {patience_counter}/{patience})")

            if patience_counter >= patience:
                print(f"\n早停触发! 最佳epoch: {best_epoch}, 最佳损失: {best_loss:.4f}")
                if best_generator_state is not None:
                    generator.load_state_dict(best_generator_state)
                break

        elif (epoch + 1) % 500 == 0:
            avg_g_loss = np.mean(g_losses[-100:])
            avg_d_loss = np.mean(d_losses[-100:])
            print(f"Epoch [{epoch + 1}/{epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}")

    if patience_counter < patience:
        print(f"CGAN训练完成! 完成所有{epochs}轮训练\n")
    else:
        print(f"CGAN训练完成! 在第{best_epoch}轮达到最佳性能\n")

    if best_generator_state is not None:
        generator.load_state_dict(best_generator_state)
    generator._earlystop_audit = dict(completed_epochs=epoch+1,best_epoch=best_epoch,best_loss=float(best_loss),patience=patience,min_delta=min_delta,check_interval=50,stopped_early=patience_counter>=patience,returned_best_checkpoint=best_generator_state is not None,loss_history=loss_history,g_losses=g_losses,d_losses=d_losses)
    return generator, scaler, device, noise_dim


# ==================== 生成合成数据 ====================
def generate_synthetic_data(generator, n_samples, n_classes, noise_dim, scaler, device, X_real):
    """生成合成数据并应用严格的数值约束"""
    generator.eval()

    synthetic_X = []
    synthetic_y = []
    samples_per_class = n_samples // n_classes

    # 计算真实数据的统计信息用于约束
    real_min = np.min(X_real, axis=0)
    real_max = np.max(X_real, axis=0)
    real_mean = np.mean(X_real, axis=0)
    real_std = np.std(X_real, axis=0)

    lower_bound = real_mean - 3 * real_std
    upper_bound = real_mean + 3 * real_std

    lower_bound = np.minimum(lower_bound, real_min)
    upper_bound = np.maximum(upper_bound, real_max)

    with torch.no_grad():
        for class_idx in range(n_classes):
            noise = torch.randn(samples_per_class, noise_dim).to(device)
            labels = torch.zeros(samples_per_class, n_classes).to(device)
            labels[:, class_idx] = 1

            gen_input = torch.cat([noise, labels], dim=1)
            fake_data = generator(gen_input).cpu().numpy()

            fake_data = scaler.inverse_transform(fake_data)
            for i in range(fake_data.shape[1]):
                fake_data[:, i] = np.clip(fake_data[:, i], lower_bound[i], upper_bound[i])

            synthetic_X.append(fake_data)
            synthetic_y.extend([class_idx] * samples_per_class)

    synthetic_X = np.vstack(synthetic_X)
    synthetic_y = np.array(synthetic_y)

    return synthetic_X, synthetic_y


# ==================== 验证生成质量 ====================

def fit_generate(z,y):
    """Train on eligible real sources only, then generate exactly70 per class."""
    assert z.shape[1]==16 and np.isfinite(z).all() and np.bincount(y).min()>1
    np.random.seed(500042);torch.manual_seed(500042)
    with contextlib.redirect_stdout(io.StringIO()):
        gen,scaler,device,noise=train_cgan_balanced(z,y,2,epochs=3000,patience=28,min_delta=.001)
    torch.manual_seed(600042)
    a,b=generate_synthetic_data(gen,140,2,noise,scaler,device,z)
    assert a.shape==(140,16) and np.bincount(b).tolist()==[70,70] and np.isfinite(a).all()
    state=dict(state_dict={k:v.detach().cpu().clone() for k,v in gen.state_dict().items()},
               scaler=scaler,noise_dim=noise,n_classes=2,feature_dim=16,gan_seed=500042,generation_seed=600042)
    return a,b,gen._earlystop_audit,state
