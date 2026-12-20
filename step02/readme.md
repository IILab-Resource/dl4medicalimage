#  第一个 CNN:模型、数据扩增与训练测试流程

今天只做三件事:

1. **搭出并训练你的第一个 CNN** —— 先 `SmallCNN` 基线,再 `ResNet2D`
2. **数据扩增** —— 训练集可以随机,验证/测试集必须完全确定
3. **训练测试流程** —— dataset → loader → 训练一个 epoch → 验证 → 保存/续训 → 测试报告

 

---

## 0. 准备

- Python 环境依赖:`torch`、`torchvision`、`numpy`、`Pillow`
- 数据:`data/01_classification_2d/MedNIST/`(6 个类别:AbdomenCT、BreastMRI、ChestCT、CXR、Hand、HeadCT,共约 5.9 万张灰度图)
  
---

## 1. 文件地图

```
day03/
├── README.md              ← 你正在读的文件
├── code/
│   ├── net2d.py           ← CNN 模型:SmallCNN(基线)+ ResNet2D
│   ├── aug2d.py           ← 数据扩增:train_transform / val_transform
│   ├── image_folder.py    ← 数据集:扫描目录、划分训练/验证/测试、ImageFolderDataset
│   ├── cls_loss.py        ← 损失函数与指标:交叉熵、Focal Loss、macro-F1、AUC…
│   ├── trainer2d.py       ← 训练器:Trainer + TrainConfig + build_loaders(今天的核心产出)
│   └── demo_03_trainer.py ← 课堂演示:从零跑通整个流程
└── assets/
```

学习顺序建议:**`net2d.py` → `aug2d.py` → `image_folder.py` → `trainer2d.py` → `demo_03_trainer.py`**,最后再看 `cls_loss.py` 里指标的实现。

---

## 2. 快速开始

```bash
 

# 完整版,约 5 分钟
python day03/code/demo_03_trainer.py

# 快速版,约 1 分钟(只用 2000 张训练图)
python day03/code/demo_03_trainer.py --quick
```

运行后会在 `runs/day03/` 下生成每组的 `last.pt`、`best.pt`、`log.txt`、`history.json`。

---

## 3. 核心一:第一个 CNN 模型(`net2d.py`)

### SmallCNN —— 最小学得会的 CNN

```
输入 (1, 64, 64)
  Conv 3x3 → BatchNorm → ReLU → MaxPool 2      → (32, 32, 32)
  Conv 3x3 → BatchNorm → ReLU → MaxPool 2      → (64, 16, 16)
  Conv 3x3 → BatchNorm → ReLU → 全局平均池化    → (128, 1, 1)
  Flatten → Linear(128, 6)                     → 6 类 logits
```

约 9.4 万参数。**先把它跑通**,因为:

- 它足够小,一个 epoch 只要几秒,你能快速看到 loss 在下降
- 它是基线:后面所有模型都要和它比

### ResNet2D —— 加了残差连接

`BasicBlock` 的核心只有一行:`out = F(x) + shortcut`。多出来的那条捷径让梯度可以直接回传,深层网络才训得动。

### 关键一课:先跑基线,再决定要不要上大网络

全量 MedNIST 实测(同划分、同优化器):

| 模型 | 参数量 | 峰值显存 | 每 epoch | 3 epoch macro-F1 |
|---|---|---|---|---|
| SmallCNN | 0.09 M | 0.48 GB | 8 s | 0.9974 |
| ResNet2D | 11.17 M | 1.67 GB | 108 s | 0.9998 |

参数量 ×124、时间 ×13,macro-F1 只涨 0.24 个点。**没有基线,后面所有数字都没有参照物。**

---

## 4. 核心二:数据扩增(`aug2d.py`)

### 两条流水线,一条随机、一条确定

| | `train_transform` | `val_transform` |
|---|---|---|
| 用途 | 训练集 | 验证集 / 测试集 |
| 随机性 | 有(随机裁剪、仿射、模糊、亮度对比度) | **完全没有**(Resize → CenterCrop → Normalize) |
| 原则 | 几何在前、强度在后 | 每次评估结果必须一模一样 |

> 验证集一旦有随机性,早停、选 best checkpoint、报告里的每个数字都失效。

### 医学图像扩增的红线(最容易照抄 ImageNet 配置而出错)

- **不要水平/垂直翻转**:"这是哪个部位"的标签会被翻转破坏
- **不要大角度旋转**:±15° 是经验上限
- **不要饱和度/色调**:医学灰度图只有强度,没有"颜色"
- **旋转/平移的填充值是 0**(CT 上约等于空气),边界会凭空出现"空气" → 角度要小、概率要低

### 动手实验

在 `train_transform` 里把某一步的 `p` 改成 0(例如旋转),重跑一次,对比验证集指标。这就是**消融实验**的最小形式。

---

## 5. 核心三:训练测试流程(`trainer2d.py`)

### 5.1 数据划分(`image_folder.py`)

- `scan_dataset(root)` → (文件列表, 标签, 类别名)
- `split_by_ratio(n, 0.15, 0.15, seed)` → 训练 / 验证 / 测试
- **先打乱再切**,且切完不要再排序:原始数据按类别连续排列,排序会把打乱抵消掉,前 N 张全落在一个类里
- 测试集不参与任何调参

### 5.2 一个 epoch 的五步

```python
for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    opt.zero_grad(set_to_none=True)      # 1) 清梯度
    with torch.autocast("cuda", dtype=torch.float16):   # AMP
        logits = model(x)               # 2) 前向
        loss = loss_fn(logits, y)
    scaler.scale(loss).backward()        # 3) 反向
    scaler.unscale_(opt)                #    先还原 fp32 再裁剪!
    clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt)                    # 4) 更新
    scaler.update()
```

记住两个"顺序反了不会报错"的坑:

- 梯度裁剪必须在 `unscale_` **之后**,否则裁的是 fp16 梯度
- 种子必须在**建模型之前**播:`Trainer` 里的 `set_seed` 管不了已经初始化好的权重 → 用 `build_model(..., seed=42)`

### 5.3 验证与测试

- `Trainer.validate()` → loss、acc、**macro-F1**、混淆矩阵
- 不平衡数据里 **macro-F1 比 accuracy 有意义**(多数类会主导 accuracy)
- `Trainer.predict(loader)` → `(y_true, y_pred, y_prob)`,之后算 AUC / 阈值都用它
- `Trainer.report(test_loader)` → 打印逐类 precision / recall / F1 + 混淆矩阵

### 5.4 保存与断点续训:checkpoint 五件套

```python
ckpt = {
    "model": ..., "optimizer": ..., "scheduler": ...,
    "scaler": ..., "rng": ...,   # python / numpy / torch / cuda + DataLoader generator
    "epoch": ..., "best": ..., "history": ..., "config": ...,
}
```

少存任何一项,续训轨迹就和"一口气训完"不同:

| 漏掉 | 后果 |
|---|---|
| optimizer | 动量丢失,loss 曲线跳变 |
| scheduler | 学习率从头开始,曲线错位 |
| rng / loader generator | 增强与采样顺序全变,曲线"接不上" |
| scaler | AMP 的 loss scale 重置 |

一致性判据**不是**"权重最大差 == 0",而是:① best 指标一致 ② 学习率曲线接得上 ③ loss 曲线无跳变。

---

## 6. 自测清单

- [ ] 能说出 SmallCNN 每一层的输出形状
- [ ] 能解释为什么验证集不能用 `train_transform`
- [ ] 能说出至少三条医学图像扩增的红线
- [ ] 能默写一个 epoch 的五步,并解释 `unscale_` 与裁剪的顺序
- [ ] 能说出 checkpoint 五件套,以及各漏一项的后果
- [ ] 能解释"为什么先跑 SmallCNN"

## 7. 常见报错

| 现象 | 原因 |
|---|---|
| `FileNotFoundError: data/...` | 数据目录不在当前路径的上级,检查 `data/01_classification_2d/MedNIST` |
| 验证指标两次不一样 | 验证集混入了随机扩增 |
| 续训后 loss 曲线断开 | checkpoint 少存了 optimizer/scheduler/rng |
| 两次训练结果不同 | 建模型之前没有 `set_seed` |
| CUDA OOM | 减小 `batch_size`,或先跑 SmallCNN |
