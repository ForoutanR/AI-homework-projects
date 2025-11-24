# AI Course Repository

This repository contains all assignments and projects for the AI/ML course.

## Repository Structure

```
AI/
├── HW4/                    # Homework 4: MDP (Markov Decision Process)
│   ├── HW4.py
│   └── MDP_template(2).ipynb
│
├── HW5/                    # Homework 5: Multi-Armed Bandits
│   └── MAB.ipynb
│
├── HW6/                    # Homework 6: Reinforcement Learning
│   ├── mountain_car.py
│   ├── approximate_mountain_car.py
│   ├── mountain_car.ipynb
│   ├── approximate_mountain.ipynb
│   └── q_learning(1).ipynb
│
├── HW8/                    # Homework 8
│   └── HW8.ipynb
│
├── Final/                  # Final Project
│   └── scientificProject2/
│       ├── ctr_prediction2.ipynb
│       ├── ts.ipynb
│       ├── sample.ipynb
│       └── README.md
│
└── README.md              # This file
```

## Assignments Overview

### Homework 4: Markov Decision Process (MDP)
- Implementation of MDP algorithms
- Value iteration and policy iteration
- Template notebook for MDP problems

### Homework 5: Multi-Armed Bandits
- Implementation of Multi-Armed Bandit algorithms
- Exploration vs. exploitation strategies
- Analysis and comparison of different bandit algorithms

### Homework 6: Reinforcement Learning
- Mountain Car problem implementation
- Approximate Q-learning
- Value function approximation
- Learning curves and visualization

### Homework 8: Advanced Topics
- Implementation of advanced AI/ML concepts

### Final Project: CTR Prediction using Multi-Armed Bandits
- Click-Through Rate prediction
- Implementation of Epsilon-Greedy, Thompson Sampling, and LinUCB algorithms
- Comprehensive data analysis and evaluation
- See [Final/scientificProject2/README.md](Final/scientificProject2/README.md) for detailed information

## Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AI
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows
```

3. Install dependencies (for Final project):
```bash
cd Final/scientificProject2
pip install -r requirements.txt
```

## Usage

Each homework assignment is in its respective directory. Navigate to the assignment folder and open the Jupyter notebooks or Python files.

### Running Homework Assignments

**Homework 4:**
```bash
cd HW4
jupyter notebook MDP_template(2).ipynb
```

**Homework 5:**
```bash
cd HW5
jupyter notebook MAB.ipynb
```

**Homework 6:**
```bash
cd HW6
jupyter notebook mountain_car.ipynb
# OR
python mountain_car.py
```

**Final Project:**
```bash
cd Final/scientificProject2
jupyter notebook ctr_prediction2.ipynb
```

## Dependencies

Common dependencies across assignments:
- `numpy` >= 1.23.0
- `pandas` >= 1.5.0
- `matplotlib` >= 3.6.0
- `seaborn` >= 0.12.0
- `jupyter` >= 1.0.0

For specific requirements, check individual assignment directories.

## Projects Completed

- ✅ Homework 4: MDP
- ✅ Homework 5: Multi-Armed Bandits
- ✅ Homework 6: Reinforcement Learning (Mountain Car)
- ✅ Homework 8
- ✅ Final Project: CTR Prediction

## Author

Course assignments and projects for AI/ML Course

## License

This repository contains course assignments and is for educational purposes.

