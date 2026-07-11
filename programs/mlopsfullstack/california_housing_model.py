"""
Linear Regression Model for California Housing Dataset
This script builds a linear regression model to predict housing prices
using the California Housing dataset from sklearn.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

# Configure visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def load_and_explore_data():
    """Load and explore the California housing dataset."""
    print("=" * 60)
    print("Loading California Housing Dataset...")
    print("=" * 60)
    
    # Load the dataset
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target
    feature_names = housing.feature_names
    
    # Create a DataFrame for easier manipulation
    df = pd.DataFrame(X, columns=feature_names)
    df['MedHouseValue'] = y
    
    # Display basic information
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nFeature Names: {list(feature_names)}")
    print("\nFirst few rows:")
    print(df.head())
    print("\nDataset Statistics:")
    print(df.describe())
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    
    return X, y, df, feature_names


def visualize_data_distributions(df, feature_names):
    """Visualize the distributions of features and target variable."""
    print("\n" + "=" * 60)
    print("Visualizing Data Distributions...")
    print("=" * 60)
    
    # Plot distributions of key features
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    feature_subset = list(feature_names)[:6]
    
    for idx, feature in enumerate(feature_subset):
        axes[idx].hist(df[feature], bins=30, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'Distribution of {feature}')
        axes[idx].set_xlabel(feature)
        axes[idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('data_distributions.png', dpi=100, bbox_inches='tight')
    print("✓ Saved: data_distributions.png")
    plt.close()
    
    # Plot target variable distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df['MedHouseValue'], bins=50, edgecolor='black', alpha=0.7, color='green')
    ax.set_title('Distribution of Median House Values')
    ax.set_xlabel('Median House Value')
    ax.set_ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('target_distribution.png', dpi=100, bbox_inches='tight')
    print("✓ Saved: target_distribution.png")
    plt.close()


def visualize_correlations(df):
    """Visualize correlations between features and target."""
    print("Visualizing Correlations...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation_matrix = df.corr()
    
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, ax=ax, cbar_kws={'label': 'Correlation'})
    ax.set_title('Correlation Matrix - California Housing Dataset')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=100, bbox_inches='tight')
    print("✓ Saved: correlation_matrix.png")
    plt.close()


def train_model(X, y):
    """Train a linear regression model."""
    print("\n" + "=" * 60)
    print("Training Linear Regression Model...")
    print("=" * 60)
    
    # Split the data into training and testing sets (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Standardize features (important for linear regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create and train the model
    print("\nTraining the model...")
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    print("✓ Model training completed!")
    
    return model, scaler, X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_model(model, X_train, X_test, y_train, y_test, feature_names):
    """Evaluate the model on training and testing sets."""
    print("\n" + "=" * 60)
    print("Model Evaluation...")
    print("=" * 60)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    print(f"\nTraining Metrics:")
    print(f"  RMSE: {train_rmse:.4f}")
    print(f"  R²:   {train_r2:.4f}")
    print(f"  MAE:  {train_mae:.4f}")
    
    print(f"\nTesting Metrics:")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  R²:   {test_r2:.4f}")
    print(f"  MAE:  {test_mae:.4f}")
    
    # Display model coefficients
    print(f"\nModel Coefficients:")
    coefficients_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', ascending=False, key=abs)
    print(coefficients_df.to_string(index=False))
    print(f"\nIntercept: {model.intercept_:.4f}")
    
    return y_test_pred, test_rmse, test_r2


def visualize_predictions(y_test, y_test_pred, test_rmse, test_r2):
    """Visualize model predictions vs actual values."""
    print("\nGenerating prediction visualizations...")
    
    # Actual vs Predicted scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    axes[0].scatter(y_test, y_test_pred, alpha=0.5, edgecolors='k')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Values')
    axes[0].set_ylabel('Predicted Values')
    axes[0].set_title('Actual vs Predicted House Values')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residuals plot
    residuals = y_test - y_test_pred
    axes[1].scatter(y_test_pred, residuals, alpha=0.5, edgecolors='k')
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Values')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residual Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predictions_analysis.png', dpi=100, bbox_inches='tight')
    print("✓ Saved: predictions_analysis.png")
    plt.close()
    
    # Residuals distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    ax.set_title('Distribution of Residuals')
    ax.set_xlabel('Residuals')
    ax.set_ylabel('Frequency')
    ax.axvline(x=0, color='r', linestyle='--', lw=2)
    plt.tight_layout()
    plt.savefig('residuals_distribution.png', dpi=100, bbox_inches='tight')
    print("✓ Saved: residuals_distribution.png")
    plt.close()


def make_predictions(model, scaler, feature_names):
    """Make predictions on new data."""
    print("\n" + "=" * 60)
    print("Making Predictions on Sample Data...")
    print("=" * 60)
    
    # Create sample data points
    print("\nSample predictions:")
    print("-" * 60)
    
    # Example 1: Average property
    sample1 = np.array([[
        -118.2437,  # Longitude
        34.0522,    # Latitude
        41.0,       # HousingMedianAge
        880.0,      # TotalRooms
        129.0,      # TotalBedrooms
        322.0,      # Population
        141.0,      # Households
        8.3252      # MedianIncome
    ]])
    
    # Example 2: Premium property
    sample2 = np.array([[
        -118.4409,
        33.9425,
        25.0,
        3000.0,
        500.0,
        1000.0,
        400.0,
        15.0
    ]])
    
    samples = [sample1, sample2]
    descriptions = ["Average Property", "Premium Property"]
    
    for sample, desc in zip(samples, descriptions):
        sample_scaled = scaler.transform(sample)
        prediction = model.predict(sample_scaled)[0]
        print(f"\n{desc}:")
        for i, feature in enumerate(feature_names):
            print(f"  {feature}: {sample[0][i]}")
        print(f"  Predicted Price (in $100k): {prediction:.4f}")
        print(f"  Estimated Price: ${prediction * 100000:,.2f}")


def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("CALIFORNIA HOUSING - LINEAR REGRESSION MODEL")
    print("=" * 60)
    
    # Load and explore data
    X, y, df, feature_names = load_and_explore_data()
    
    # Visualize data
    visualize_data_distributions(df, feature_names)
    visualize_correlations(df)
    
    # Train model
    model, scaler, X_train_scaled, X_test_scaled, y_train, y_test = train_model(X, y)
    
    # Evaluate model
    y_test_pred, test_rmse, test_r2 = evaluate_model(
        model, X_train_scaled, X_test_scaled, y_train, y_test, feature_names
    )
    
    # Visualize predictions
    visualize_predictions(y_test, y_test_pred, test_rmse, test_r2)
    
    # Make sample predictions
    make_predictions(model, scaler, feature_names)
    
    print("\n" + "=" * 60)
    print("✓ Model training and evaluation completed!")
    print("=" * 60)
    print("\nGenerated visualizations:")
    print("  1. data_distributions.png - Feature distributions")
    print("  2. target_distribution.png - Target variable distribution")
    print("  3. correlation_matrix.png - Feature correlations")
    print("  4. predictions_analysis.png - Actual vs Predicted & Residuals")
    print("  5. residuals_distribution.png - Residuals histogram")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()
