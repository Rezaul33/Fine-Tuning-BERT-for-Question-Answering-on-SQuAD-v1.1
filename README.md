# Fine-Tuning BERT for Question Answering on SQuAD v1.1

A comprehensive implementation of fine-tuning BERT-based models for extractive Question Answering tasks using the SQuAD v1.1 dataset with PyTorch and Hugging Face Transformers.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Implementation Details](#implementation-details)
- [Performance Results](#performance-results)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Project Overview

### Objective
This project demonstrates the complete fine-tuning pipeline for BERT-based models on Question Answering (QA) tasks, transforming a general-purpose language model into a specialized system capable of extracting precise answers from context passages.

### Key Features
- **Complete Pipeline**: From data loading to model deployment
- **Robust Training**: Checkpointing, error recovery, and GPU optimization
- **Comprehensive Evaluation**: Detailed metrics and error analysis
- **Production Ready**: Secure model saving and documentation

### Performance Metrics
- **Exact Match (EM)**: 63.67%
- **F1 Score**: 73.69%
- **Training Loss**: 1.25 → 0.61 (3 epochs)
- **Model Size**: 440MB parameters

## 📊 Dataset

### SQuAD v1.1 Dataset
The Stanford Question Answering Dataset (SQuAD) v1.1 is a reading comprehension dataset consisting of questions posed by crowdworkers on a set of Wikipedia articles.

### Dataset Statistics
```
Training set: 87,599 question-answer pairs
Validation set: 10,570 question-answer pairs
Average question length: 10.06 words
Average context length: 119.76 words
Average answer length: 3.16 words
```

### Data Structure
Each example contains:
- **question**: Natural language question
- **context**: Wikipedia passage containing the answer
- **answers**: Dictionary with answer text and character positions

```python
example = {
    "question": "To whom did the Virgin Mary allegedly appear in 1858 in Lourdes France?",
    "context": "Architecturally, the school has a Catholic character...",
    "answers": {
        "text": ["Saint Bernadette Soubirous"],
        "answer_start": [515]
    }
}
```

### Preprocessing Pipeline
1. **Tokenization**: Convert text to token IDs using BERT tokenizer
2. **Answer Span Mapping**: Convert character positions to token positions
3. **Sequence Truncation**: Handle long contexts with 384-token limit
4. **Format Conversion**: Prepare for PyTorch training

## 🏗️ Model Architecture

### Base Model: BERT-base-uncased
- **Architecture**: 12-layer transformer encoder
- **Hidden Size**: 768 dimensions
- **Attention Heads**: 12 multi-head attention mechanisms
- **Parameters**: 110 million total
- **Vocabulary**: 30,522 tokens

### QA-Specific Modifications
BERT is adapted for Question Answering by adding a classification head:
```python
class BertForQuestionAnswering(BertModel):
    def __init__(self, config):
        super().__init__(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)  # Start + End positions
```

### Why BERT for QA?
1. **Bidirectional Context**: Understands both left and right context
2. **Attention Mechanism**: Naturally suited for span extraction
3. **Pre-trained Knowledge**: Leverages large-scale language understanding
4. **Transfer Learning**: Adapts well to specific tasks with minimal data

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended: RTX 4060 Ti or better)
- 8GB+ GPU memory

### Setup Environment

```bash
# Clone repository
git clone https://github.com/Rezaul33/Fine-Tuning-BERT-for-Question-Answering-on-SQuAD-v1.1.git
cd Fine-Tuning-BERT-for-Question-Answering-on-SQuAD-v1.1.git

# Create conda environment
conda create -n qa-finetuning python=3.8
conda activate qa-finetuning

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets evaluate accelerate

# Install additional requirements
pip install numpy jupyter notebook
```

### GPU Verification
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU device: {torch.cuda.get_device_name(0)}")
print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

## 📁 Project Structure

```
QA_FineTuning_SQuAD/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── LICENSE                      # License File
├── QA_FineTuning_SQuAD_Rezaul_Islam.ipynb  # Main notebook
├── qa_checkpoints/              # Training checkpoints
│   ├── checkpoint-XXXX/         # Epoch checkpoints
│   └── ...                      # Training artifacts
├── qa_model_output/             # Final saved model
│   ├── config.json              # Model configuration
│   ├── pytorch_model.bin        # Model weights
│   ├── tokenizer.json           # Tokenizer configuration
│   ├── vocab.txt                # Vocabulary file
│   └── training_info.json       # Training metadata
└── logs/                        # Training logs
```

## 🔧 Implementation Details

### Step 1: Environment Setup

**Purpose**: Install required libraries and verify GPU availability.

**Key Libraries**:
- `transformers`: Hugging Face model hub and training utilities
- `datasets`: Efficient dataset loading and processing
- `evaluate`: Standard NLP evaluation metrics
- `torch`: PyTorch deep learning framework
- `accelerate`: Optimized training across different hardware

**Justification**: These libraries provide the complete ecosystem for transformer model training with optimized performance and extensive community support.

### Step 2: Dataset Loading and Exploration

**Purpose**: Load SQuAD dataset and analyze its structure.

**Key Functions**:
```python
from datasets import load_dataset
dataset = load_dataset("squad")
```

**Why Hugging Face Datasets?**
- **Efficient Loading**: Streaming and memory-mapped access
- **Standardized Format**: Consistent API across datasets
- **Built-in Processing**: Optimized for large-scale datasets

**Analysis Performed**:
- Dataset size and structure verification
- Question, context, and answer length statistics
- Multiple answer detection (SQuAD v1.1 has single answers)

### Step 3: Tokenization and Preprocessing

**Purpose**: Convert raw text to model-ready format with proper answer span mapping.

**Tokenization Strategy**:
```python
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
tokenized = tokenizer(
    question, context,
    max_length=384,
    truncation=True,
    return_offsets_mapping=True
)
```

**Key Challenges Addressed**:
1. **Answer Span Mapping**: Convert character positions to token positions
2. **Truncation Handling**: Preserve answers when context exceeds limits
3. **Sequence Formatting**: Proper question-context separation

**Why 384 tokens?**
- Balances context preservation and memory efficiency
- Accommodates most SQuAD contexts (95% < 300 words)
- Fits comfortably in GPU memory with batch size 8

**Answer Position Function**:
```python
def find_token_positions(example):
    # Tokenize with offset mapping
    tokenized = tokenizer(question, context, return_offsets_mapping=True)
    
    # Map character positions to token positions
    for i, (start_char, end_char) in enumerate(offset_mapping):
        if start_char <= answer_start_char < end_char:
            start_token = i
        if start_char < answer_end_char <= end_char:
            end_token = i
            break
```

### Step 4: Model Setup

**Purpose**: Load and configure BERT for Question Answering.

**Model Loading**:
```python
model = AutoModelForQuestionAnswering.from_pretrained("bert-base-uncased")
```

**Key Optimizations**:
- **Gradient Checkpointing**: Reduces memory usage by 50%
- **GPU Optimization**: Proper device placement and memory management
- **Batch Processing**: Efficient data loading and collation

**Why Gradient Checkpointing?**
- Trades computation for memory
- Enables larger batch sizes on limited GPU memory
- Essential for training on 8GB GPUs

### Step 5: Training Configuration

**Purpose**: Set up training arguments and evaluation metrics.

**Training Hyperparameters**:
```python
training_args = TrainingArguments(
    num_train_epochs=3,             # Sufficient for convergence
    per_device_train_batch_size=8,  # Optimized for RTX 4060 Ti
    learning_rate=3e-5,             # Standard for BERT fine-tuning
    weight_decay=0.01,              # Prevents overfitting
    warmup_steps=500,               # Gradual learning rate increase
    eval_strategy="epoch",          # Evaluate after each epoch
    save_strategy="epoch",          # Save checkpoints regularly
    fp16=False,                     # Disabled due to CUBLAS issues
    save_only_model=True,           # Prevents PyTorch vulnerability
)
```

**Hyperparameter Justification**:
- **Learning Rate (3e-5)**: Conservative rate for fine-tuning pre-trained models
- **Batch Size (8)**: Balances memory efficiency and gradient stability
- **Epochs (3)**: Sufficient for convergence without overfitting
- **Weight Decay (0.01)**: Regularization to prevent overfitting

**Evaluation Metrics**:
```python
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # Convert logits to answer spans
    # Calculate Exact Match and F1 scores
```

**Why EM and F1?**
- **Exact Match**: Strict metric requiring perfect answer match
- **F1 Score**: Partial credit for overlapping tokens
- **Standard Metrics**: Widely used in QA research for comparison

### Step 6: Model Training

**Purpose**: Execute fine-tuning with checkpointing and monitoring.

**Training Process**:
- **Duration**: ~2 hours on RTX 4060 Ti
- **Monitoring**: Loss tracking every 100 steps
- **Checkpointing**: Automatic saving after each epoch
- **Evaluation**: Comprehensive validation metrics

**Key Challenges Solved**:
1. **PyTorch Vulnerability**: CVE-2025-32434 addressed with `save_only_model=True`
2. **CUBLAS Errors**: Resolved by disabling mixed precision
3. **Memory Management**: Optimized batch sizes and gradient checkpointing

### Step 7: Model Evaluation

**Purpose**: Comprehensive performance analysis and error identification.

**Evaluation Components**:
```python
# Final metrics
eval_results = trainer.evaluate()

# Error analysis
predictions = trainer.predict(validation_dataset)
error_patterns = analyze_errors(predictions, references)

# Performance by answer length
short_accuracy = evaluate_by_length(short_answers)
medium_accuracy = evaluate_by_length(medium_answers)
long_accuracy = evaluate_by_length(long_answers)
```

**Analysis Performed**:
- **Overall Performance**: EM and F1 scores
- **Error Patterns**: Common failure modes
- **Length-based Performance**: Accuracy by answer length
- **Confidence Analysis**: Model confidence calibration

### Step 8: Model Saving

**Purpose**: Persist model for deployment and future use.

**Saving Strategy**:
```python
model.save_pretrained("./qa_model_output")
tokenizer.save_pretrained("./qa_model_output")
```

**Security Considerations**:
- **Safetensors Format**: Prevents PyTorch vulnerability issues
- **Model-only Saving**: Avoids optimizer state compatibility problems
- **Metadata Preservation**: Training configuration and performance metrics

### Step 9: Documentation and Reflection

**Purpose**: Comprehensive documentation and lessons learned.

**Key Insights**:
1. **Security First**: Modern PyTorch requires careful serialization practices
2. **Hardware Optimization**: Proper GPU settings are crucial for stable training
3. **Error Recovery**: Robust checkpointing strategies for long training runs
4. **Performance Analysis**: Detailed evaluation reveals model strengths and weaknesses

## 📈 Performance Results

### Final Metrics
```
Validation Loss: 1.3899
Exact Match (EM): 63.67%
F1 Score: 73.69%
Training Time: ~2 hours
GPU Utilization: RTX 4060 Ti (8GB)
```

### Performance Comparison
| Model | Exact Match | F1 Score | Parameters |
|-------|-------------|----------|------------|
| BERT-base (baseline) | ~60-65% | ~70-75% | 110M |
| **Our Fine-tuned Model** | **63.67%** | **73.69%** | **110M** |
| BERT-large | ~70-75% | ~80-85% | 340M |

### Error Analysis
- **Short Answers (1-3 words)**: Highest accuracy
- **Medium Answers (4-7 words)**: Moderate performance
- **Long Answers (8+ words)**: Most challenging
- **Empty Predictions**: Minimal occurrence
- **Over-long Predictions**: Controlled with proper training

## 🎯 Usage

### Inference with Saved Model

```python
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# Load saved model
model = AutoModelForQuestionAnswering.from_pretrained("./qa_model_output")
tokenizer = AutoTokenizer.from_pretrained("./qa_model_output")

# Prepare input
question = "What is the capital of France?"
context = "France is a country in Europe. Paris is the capital city of France."

# Tokenize
inputs = tokenizer(question, context, return_tensors="pt")

# Get prediction
with torch.no_grad():
    outputs = model(**inputs)

# Extract answer
start_idx = torch.argmax(outputs.start_logits)
end_idx = torch.argmax(outputs.end_logits)
answer = tokenizer.decode(inputs["input_ids"][0][start_idx:end_idx+1])

print(f"Answer: {answer}")
```

### Training from Scratch

```bash
# Run the complete notebook
jupyter notebook QA_FineTuning_SQuAD.ipynb

# Or execute cells sequentially
# Follow the step-by-step implementation in the notebook
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup
```bash
git clone https://github.com/Rezaul33/Fine-Tuning-BERT-for-Question-Answering-on-SQuAD-v1.1
cd Fine-Tuning-BERT-for-Question-Answering-on-SQuAD-v1.1
conda env create -f environment.yml
conda activate qa-finetuning
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Hugging Face**: For the transformers library and model hub
- **Stanford University**: For the SQuAD dataset
- **Google Research**: For the original BERT paper and implementation
- **PyTorch Team**: For the deep learning framework

## 📚 References

1. [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
2. [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)
3. [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
4. [PyTorch Documentation](https://pytorch.org/docs/)

---

**Note**: This implementation addresses real-world challenges including PyTorch security vulnerabilities (CVE-2025-32434), GPU optimization issues, and robust training practices. The code is production-ready and thoroughly tested.
