# CTR Prediction using Multi-Armed Bandit Algorithms

This project implements and compares various Multi-Armed Bandit (MAB) algorithms for Click-Through Rate (CTR) prediction and optimization. The project explores both contextual and non-contextual bandit algorithms to maximize ad click rates.

## Project Overview

This project focuses on CTR optimization using Multi-Armed Bandit algorithms, which are essential for online advertising and recommendation systems. The implementation includes:

- **Data Preprocessing and Exploratory Data Analysis (EDA)**
- **Multiple Bandit Algorithms** (Epsilon-Greedy, Thompson Sampling, LinUCB)
- **Contextual Bandit Approaches** using feature hashing
- **Performance Comparison and Evaluation**

## Algorithms Implemented

### 1. Epsilon-Greedy Algorithm
- **Type**: Non-contextual bandit
- **Strategy**: Balances exploration (ε) and exploitation (1-ε)
- **Parameters**: `epsilon` (exploration rate, default: 0.1)

### 2. Thompson Sampling
- **Type**: Non-contextual bandit
- **Strategy**: Bayesian approach using Beta-Bernoulli distribution
- **Advantage**: Naturally balances exploration and exploitation

### 3. LinUCB (Linear Upper Confidence Bound)
- **Type**: Contextual bandit
- **Strategy**: Uses linear models with upper confidence bounds
- **Parameters**: `alpha` (exploration parameter, default: 0.1)
- **Features**: Supports contextual features for better personalization

## Project Structure

```
scientificProject2/
│
├── data/                      # Dataset directory
│   ├── Ads_CTR_Optimisation.csv
│   ├── my_data.csv
│   ├── train.csv
│   ├── test.csv
│   └── *.gz                   # Compressed data files
│
├── models/                    # Saved models directory
│
├── notebooks/                 # Jupyter notebooks
│   ├── ctr_prediction2.ipynb  # Main notebook with EDA and all algorithms
│   ├── ts.ipynb               # Thompson Sampling implementation
│   └── sample.ipynb           # Sample implementations
│
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── .gitignore                # Git ignore rules
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd scientificProject2
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On macOS/Linux:
   source venv/bin/activate
   
   # On Windows:
   venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

## Usage

### Running the Main Notebook

1. Open `ctr_prediction2.ipynb` in Jupyter Notebook
2. Ensure the data files are in the `data/` directory
3. Run cells sequentially to:
   - Load and preprocess data
   - Perform exploratory data analysis
   - Implement bandit algorithms
   - Compare algorithm performance

### Key Features

#### Data Preprocessing
- Missing value handling
- Feature encoding and factorization
- Outlier detection using z-scores
- Temporal feature extraction (hour, day of week)

#### Feature Engineering
- Feature hashing for high-dimensional categorical features
- Context feature extraction (hour, banner position, device type, etc.)
- Dimensionality reduction using hashing techniques

#### Algorithm Evaluation
- Cumulative reward tracking
- Regret analysis
- Arm selection frequency visualization
- Learning curve comparisons

## Data Format

The project expects data in CSV format with the following key columns:
- `click`: Binary target variable (0 or 1)
- `app_id`: Application identifier for arm selection
- `hour`: Temporal feature (format: YYMMDDHH)
- `C1-C21`: Various categorical and numerical features
- Other contextual features (banner_pos, device_type, etc.)

## Results and Visualizations

The notebooks generate several visualizations:
- Distribution of features
- Correlation matrices
- Cumulative reward comparisons
- Arm selection frequencies
- Exploration vs. exploitation analysis
- Learning curves for different algorithms

## Algorithm Comparison

### Performance Metrics
- **Cumulative Reward**: Total clicks obtained
- **Click-Through Rate**: Percentage of successful clicks
- **Regret**: Difference between optimal and actual performance

### Expected Performance
- **LinUCB**: Typically performs best when contextual features are informative
- **Thompson Sampling**: Often outperforms Epsilon-Greedy
- **Epsilon-Greedy**: Simple baseline, good for comparison

## Dependencies

- `pandas` >= 1.5.0: Data manipulation and analysis
- `numpy` >= 1.23.0: Numerical computations
- `matplotlib` >= 3.6.0: Plotting and visualization
- `seaborn` >= 0.12.0: Statistical visualization
- `scipy` >= 1.9.0: Statistical functions
- `scikit-learn` >= 1.1.0: Feature hashing and ML utilities
- `jupyter` >= 1.0.0: Interactive notebook environment

## Project Details

### Features Implemented

1. **Data Exploration**:
   - Descriptive statistics
   - Missing value analysis
   - Outlier detection
   - Feature distribution analysis

2. **Bandit Algorithms**:
   - Epsilon-Greedy with configurable exploration rate
   - Thompson Sampling with Beta-Bernoulli distribution
   - LinUCB with contextual features and rank-1 updates

3. **Evaluation**:
   - Offline evaluation methodology
   - Cumulative reward tracking
   - Algorithm comparison visualizations

## Results Summary

This project successfully implements and compares three Multi-Armed Bandit algorithms:

1. **Epsilon-Greedy**: Provides a simple baseline for comparison with configurable exploration rate
2. **Thompson Sampling**: Bayesian approach that naturally balances exploration and exploitation
3. **LinUCB**: Contextual bandit algorithm that leverages feature information for better decision-making

### Key Achievements

- ✅ Complete data preprocessing and exploratory data analysis pipeline
- ✅ Implementation of three different bandit algorithms
- ✅ Comprehensive evaluation metrics and visualizations
- ✅ Feature engineering with feature hashing for high-dimensional data
- ✅ Comparison and analysis of algorithm performance

## Future Improvements

- [ ] Implement UCB (Upper Confidence Bound) algorithm
- [ ] Add more contextual bandit algorithms (e.g., Neural Contextual Bandits)
- [ ] Implement A/B testing framework
- [ ] Add hyperparameter tuning capabilities
- [ ] Extend to multi-objective optimization
- [ ] Add real-time serving capabilities

## References

- Li, L., et al. (2010). "A Contextual-Bandit Approach to Personalized News Article Recommendation"
- Agrawal, S., & Goyal, N. (2012). "Thompson Sampling for Contextual Bandits with Linear Payoffs"
- Sutton, R. S., & Barto, A. G. (2018). "Reinforcement Learning: An Introduction"

## License

This project is for educational purposes as part of a university course.

## Project Status

✅ **Project Completed**

All core functionalities have been implemented and tested:
- Data preprocessing and EDA
- Three bandit algorithms (Epsilon-Greedy, Thompson Sampling, LinUCB)
- Performance evaluation and comparison
- Comprehensive documentation

## Author

Course Project - AI/ML Course

## Acknowledgments

- Avazu dataset for CTR prediction
- Research papers on Multi-Armed Bandit algorithms
- University course materials and guidance

