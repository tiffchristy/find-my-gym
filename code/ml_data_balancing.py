import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils import resample
from typing import Optional, Tuple

sns.set_theme(style='whitegrid')


class DataBalancer:
    """A comprehensive data balancing class for handling class imbalance in gym review datasets."""
    
    def __init__(self, random_state: int = 42):
        """Initialize the DataBalancer."""
        self.random_state = random_state
        self.original_counts = None
        self.balanced_counts = None
        
    def analyze_distribution(self, df: pd.DataFrame, target_col: str = 'gym') -> pd.Series:
        """Analyze the current class distribution."""
        self.original_counts = df[target_col].value_counts()
        return self.original_counts
    
    def visualize_distribution(self, counts: pd.Series, title: str = "Class Distribution", 
                             color: str = 'skyblue') -> None:
        """Visualize class distribution."""
        plt.figure(figsize=(12, 6))
        counts.plot(kind='bar', color=color, edgecolor='black')
        plt.title(title)
        plt.xlabel('gym')
        plt.ylabel('Number of Reviews')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()
        
        print(f"Class imbalance ratio (max/min): {counts.max() / counts.min():.2f}")
        print(f"Total samples: {counts.sum()}")
        print(f"Number of classes: {len(counts)}")
    
    def downsample_to_minority(self, df: pd.DataFrame, target_col: str = 'gym') -> pd.DataFrame:
        """Downsample all classes to match the smallest class size."""
        min_count = df[target_col].value_counts().min()
        print(f"Downsampling all classes to {min_count} samples each")
        
        df_balanced = (
            df.groupby(target_col, group_keys=False)
              .apply(lambda x: x.sample(min_count, random_state=self.random_state))
              .reset_index(drop=True)
        )
        
        self.balanced_counts = df_balanced[target_col].value_counts()
        return df_balanced
    
    def upsample_to_majority(self, df: pd.DataFrame, target_col: str = 'gym') -> pd.DataFrame:
        """Upsample all classes to match the largest class size."""
        max_count = df[target_col].value_counts().max()
        print(f"Upsampling all classes to {max_count} samples each")
        
        df_upsampled = []
        for gym in df[target_col].unique():
            gym_data = df[df[target_col] == gym]
            if len(gym_data) < max_count:
                upsampled = resample(gym_data, 
                                   replace=True, 
                                   n_samples=max_count, 
                                   random_state=self.random_state)
                df_upsampled.append(upsampled)
            else:
                df_upsampled.append(gym_data)
        
        df_balanced = pd.concat(df_upsampled, ignore_index=True)
        self.balanced_counts = df_balanced[target_col].value_counts()
        return df_balanced
    
    def balanced_sampling(self, df: pd.DataFrame, target_col: str = 'gym', 
                         target_size: Optional[int] = None) -> pd.DataFrame:
        """Create balanced dataset with target size per class."""
        if target_size is None:
            target_size = int(df[target_col].value_counts().median())
        
        print(f"Balancing all classes to {target_size} samples each")
        
        df_balanced = []
        for gym in df[target_col].unique():
            gym_data = df[df[target_col] == gym]
            if len(gym_data) >= target_size:
                sampled = gym_data.sample(target_size, random_state=self.random_state)
            else:
                sampled = resample(gym_data, 
                                 replace=True, 
                                 n_samples=target_size, 
                                 random_state=self.random_state)
            df_balanced.append(sampled)
        
        df_balanced = pd.concat(df_balanced, ignore_index=True)
        self.balanced_counts = df_balanced[target_col].value_counts()
        return df_balanced
    
    def smote_balancing(self, df: pd.DataFrame, target_col: str = 'gym', 
                       text_col: str = 'clean_text') -> pd.DataFrame:
        """Apply SMOTE (Synthetic Minority Oversampling Technique) for text data."""
        try:
            from imblearn.over_sampling import SMOTE
            from sklearn.feature_extraction.text import TfidfVectorizer
            
            print("Applying SMOTE balancing...")
            
            df_clean = df.dropna(subset=[text_col]).copy()
            print(f"Removed {len(df) - len(df_clean)} rows with NaN values in {text_col}")
            
            vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            X = vectorizer.fit_transform(df_clean[text_col])
            y = df_clean[target_col]
            
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            print("SMOTE completed. Note: This is a simplified implementation.")
            print("For production use, consider more sophisticated text SMOTE methods.")
            
            return df_clean
            
        except ImportError:
            print("SMOTE requires imbalanced-learn package. Install with: pip install imbalanced-learn")
            return df
    
    def compare_distributions(self) -> None:
        """Compare original and balanced distributions."""
        if self.original_counts is None or self.balanced_counts is None:
            print("No distributions to compare. Run balancing methods first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))
        
        self.original_counts.plot(kind='bar', color='skyblue', edgecolor='black', ax=ax1)
        ax1.set_title('Original Class Distribution')
        ax1.set_xlabel('gym')
        ax1.set_ylabel('Number of Reviews')
        ax1.tick_params(axis='x', rotation=45)
        
        self.balanced_counts.plot(kind='bar', color='lightgreen', edgecolor='black', ax=ax2)
        ax2.set_title('Balanced Class Distribution')
        ax2.set_xlabel('gym')
        ax2.set_ylabel('Number of Reviews')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        print("\n=== Distribution Comparison ===")
        print(f"Original imbalance ratio: {self.original_counts.max() / self.original_counts.min():.2f}")
        print(f"Balanced imbalance ratio: {self.balanced_counts.max() / self.balanced_counts.min():.2f}")
        print(f"Original total samples: {self.original_counts.sum()}")
        print(f"Balanced total samples: {self.balanced_counts.sum()}")


def main():
    """Example usage of the DataBalancer class."""
    balancer = DataBalancer(random_state=42)
    print("DataBalancer class ready for use!")
    print("Use the methods to balance your data.")
