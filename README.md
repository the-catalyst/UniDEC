# UniDEC: Unified Dual-Encoder for Extreme Classification

UniDEC is a state-of-the-art deep learning framework for extreme multi-label classification that implements a unified dual-encoder architecture. The framework combines contrastive learning with classification to handle large-scale multi-label datasets efficiently.

## Key Features

- **Dual-encoder Architecture**: Combines contrastive learning and classification for improved performance
- **Multiple Model Variants**:
  - UniDEC: Full dual-encoder with both contrastive and classification heads
  - SupConDR: Supervised contrastive learning variant
  - LLM-based: Support for large language models like Phi-3
- **Efficient Training**:
  - Multi-GPU training support via Accelerate
  - Dynamic batch clustering for optimized training
  - Hard negative mining for improved performance
  - Unified training runner for both single and multi-GPU training
- **Advanced Features**:
  - Approximate nearest neighbor search (ANNS) for efficient inference
  - Multiple loss functions (SupCon, Balanced-SupCon, Decoupled-SupCon)
  - Support for various pre-trained language models
  - Efficient dense clustering for large-scale datasets
  - Hydra configuration management
  - Type hints and comprehensive documentation

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/UniDEC.git
cd UniDEC

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
UniDEC/
├── config.yaml           # Hydra configuration file
├── data/
│   ├── data_utils.py    # Data processing utilities
│   ├── XMLDataset.py    # Dataset classes for XML data
│   ├── cluster.py       # Clustering utilities
│   └── tree.py         # Tree-based data structures
├── models/
│   ├── __init__.py     # Model package initialization
│   ├── UniDEC.py       # Main UniDEC model implementation
│   ├── SupConDR.py     # Supervised Contrastive Dual-Encoder
│   ├── llm.py          # Language model implementations
│   └── anns.py         # Approximate nearest neighbor search
├── dense_clustering.py # Dense embedding clustering
├── Runner.py           # Unified training runner
├── main.py            # Main training script
└── README.md          # Project documentation
```

## Code Organization

The codebase follows a modular and well-organized structure with comprehensive type hints and documentation:

### Configuration
- `config.yaml`: Hydra configuration file with default parameters
  - Data configuration
  - Model configuration
  - Training configuration
  - Clustering configuration
  - Hardware configuration

### Models
- `models/UniDEC.py`: Main dual-encoder model with both contrastive and classification heads
- `models/SupConDR.py`: Supervised contrastive learning variant
- `models/llm.py`: Language model implementations with LoRA fine-tuning
- `models/anns.py`: Efficient approximate nearest neighbor search implementations

### Data Processing
- `data/XMLDataset.py`: Dataset classes for extreme multi-label classification
- `data/data_utils.py`: Data loading and preprocessing utilities
- `data/cluster.py`: Clustering algorithms for label organization
- `data/tree.py`: Tree-based data structures for efficient label access

### Training
- `Runner.py`: Unified training runner for both single and multi-GPU training
- `main.py`: Command-line interface with Hydra configuration
- `dense_clustering.py`: Efficient clustering of dense embeddings

## Usage

### Basic Training

```bash
# Using default configuration
python main.py

# Using custom configuration
python main.py \
    data.dir=/path/to/data \
    data.dataset=DATASET_NAME \
    model.encoder=UniDEC \
    model.pre_trained_model=distilbert \
    data.batch_size=1024 \
    model.learning_rate=1e-4 \
    model.num_epochs=150
```

### Advanced Training Options

```bash
python main.py \
    data.dir=/path/to/data \
    data.dataset=DATASET_NAME \
    model.encoder=UniDEC \
    model.pre_trained_model=phi3 \
    data.batch_size=1024 \
    model.learning_rate=1e-4 \
    model.num_epochs=150 \
    clustering.start_epoch=5 \
    clustering.update_frequency=5 \
    training.num_pos=3 \
    training.num_negs=6 \
    model.loss_lambda=0.5 \
    model.temperature=18.0
```

### Configuration Parameters

#### Data Configuration
```yaml
data:
  dir: "/path/to/data"
  dataset: "LF-AmazonTitles-131K"
  batch_size: 1024
  label_pool_size: 4000
  shortlist_size: 100
```

#### Model Configuration
```yaml
model:
  encoder: "UniDEC"
  pre_trained_model: "distilbert"
  hidden_dims: 384
  contrastive_dims: 384
  loss_lambda: 0.5
  temperature: 18.0
  learning_rate: 1e-4
  num_epochs: 150
```

#### Training Configuration
```yaml
training:
  num_pos: 3
  num_negs: 6
  update_pos: -1
  add_bce_loss: false
  score_fusion: false
```

#### Clustering Configuration
```yaml
clustering:
  start_epoch: 5
  update_frequency: 5
  rebatch: false
  re_hnm: false
```

#### Hardware Configuration
```yaml
hardware:
  num_workers: 4
  label_batch_size: 8192
  mixed_precision: "bf16"
  pin_memory: true
```

## Model Architectures

### UniDEC
The main model architecture that combines:
- Contrastive learning for label-document matching
- Classification head for direct label prediction
- Dual-encoder structure for efficient inference
- Support for multiple loss functions

### SupConDR
A supervised contrastive learning variant that focuses on:
- Hard negative mining
- Label-aware contrastive learning
- Efficient batch processing
- Dual loss computation

### LLM-based Models
Support for large language models:
- Phi-3 integration
- LoRA fine-tuning
- Efficient inference with ANNS

## Recent Updates

- Added Hydra configuration management
- Improved code organization and documentation
- Added comprehensive type hints
- Unified training runner for single and multi-GPU
- Enhanced error handling and logging
- Improved memory management
- Better device handling
- More efficient tensor operations

## Citation

If you use this code in your research, please cite:

```bibtex
@article{unidec2024,
  title={UniDEC: Unified Dual-Encoder for Extreme Classification},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details. 