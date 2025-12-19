"""
Cancer Diagnosis Classification using Apache Spark MLlib

This script trains and evaluates two machine learning models:
1. Logistic Regression
2. Decision Tree Classifier

Dataset: Binary classification (B = Benign, M = Malignant)
"""

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql.functions import col

# Initialize Spark Session
print("Initializing Spark Session...")
spark = SparkSession.builder \
    .appName("CancerClassification") \
    .master("local[*]") \
    .getOrCreate()

# Load the dataset
print("\nLoading dataset...")
df = spark.read.csv("project3_data (2).csv", header=True, inferSchema=True)

# Display basic information about the dataset
print(f"Total samples: {df.count()}")
print(f"Total features: {len(df.columns) - 2}")  # Excluding 'id' and 'diagnosis'
print("\nFirst few rows:")
df.select("id", "diagnosis").show(5)

# Check label distribution
print("\nLabel distribution:")
df.groupBy("diagnosis").count().show()

# Step 1: Encode labels (B → 0, M → 1)
print("\nEncoding labels: B → 0, M → 1...")
label_indexer = StringIndexer(inputCol="diagnosis", outputCol="label")
df = label_indexer.fit(df).transform(df)

# Verify encoding
print("\nLabel encoding verification:")
df.select("diagnosis", "label").distinct().orderBy("label").show()

# Step 2: Prepare feature columns (exclude 'id' and 'diagnosis')
feature_columns = [col_name for col_name in df.columns 
                   if col_name not in ['id', 'diagnosis', 'label']]

print(f"\nUsing {len(feature_columns)} features for classification")
print(f"Feature columns: {feature_columns[:5]}... (showing first 5)")

# Step 3: Use VectorAssembler to combine all features into a single vector
print("\nAssembling features using VectorAssembler...")
assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)
df = assembler.transform(df)

# Select only necessary columns for modeling
df_model = df.select("features", "label")

# Step 4: Split data into training (80%) and testing (20%)
print("\nSplitting data: 80% training, 20% testing...")
train_data, test_data = df_model.randomSplit([0.8, 0.2], seed=42)

print(f"Training samples: {train_data.count()}")
print(f"Testing samples: {test_data.count()}")

# ============================================================================
# Model 1: Logistic Regression
# ============================================================================
print("\n" + "="*70)
print("MODEL 1: LOGISTIC REGRESSION")
print("="*70)

# Train Logistic Regression model
print("\nTraining Logistic Regression model...")
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100)
lr_model = lr.fit(train_data)

# Make predictions on test data
print("Making predictions on test data...")
lr_predictions = lr_model.transform(test_data)

# Evaluate the model
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

# Calculate metrics
lr_accuracy = evaluator.evaluate(lr_predictions)

evaluator.setMetricName("weightedPrecision")
lr_precision = evaluator.evaluate(lr_predictions)

evaluator.setMetricName("weightedRecall")
lr_recall = evaluator.evaluate(lr_predictions)

evaluator.setMetricName("f1")
lr_f1 = evaluator.evaluate(lr_predictions)

# Print results
print("\n" + "-"*70)
print("Logistic Regression Results:")
print("-"*70)
print(f"Accuracy:  {lr_accuracy:.4f}")
print(f"Precision: {lr_precision:.4f}")
print(f"Recall:    {lr_recall:.4f}")
print(f"F1 Score:  {lr_f1:.4f}")
print("-"*70)

# ============================================================================
# Model 2: Decision Tree Classifier
# ============================================================================
print("\n" + "="*70)
print("MODEL 2: DECISION TREE CLASSIFIER")
print("="*70)

# Train Decision Tree model
print("\nTraining Decision Tree Classifier...")
dt = DecisionTreeClassifier(featuresCol="features", labelCol="label", seed=42)
dt_model = dt.fit(train_data)

# Make predictions on test data
print("Making predictions on test data...")
dt_predictions = dt_model.transform(test_data)

# Evaluate the model
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

# Calculate metrics
dt_accuracy = evaluator.evaluate(dt_predictions)

evaluator.setMetricName("weightedPrecision")
dt_precision = evaluator.evaluate(dt_predictions)

evaluator.setMetricName("weightedRecall")
dt_recall = evaluator.evaluate(dt_predictions)

evaluator.setMetricName("f1")
dt_f1 = evaluator.evaluate(dt_predictions)

# Print results
print("\n" + "-"*70)
print("Decision Tree Classifier Results:")
print("-"*70)
print(f"Accuracy:  {dt_accuracy:.4f}")
print(f"Precision: {dt_precision:.4f}")
print(f"Recall:    {dt_recall:.4f}")
print(f"F1 Score:  {dt_f1:.4f}")
print("-"*70)

# ============================================================================
# Summary Comparison
# ============================================================================
print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)
print(f"{'Metric':<12} {'Logistic Regression':<20} {'Decision Tree':<20}")
print("-"*70)
print(f"{'Accuracy':<12} {lr_accuracy:<20.4f} {dt_accuracy:<20.4f}")
print(f"{'Precision':<12} {lr_precision:<20.4f} {dt_precision:<20.4f}")
print(f"{'Recall':<12} {lr_recall:<20.4f} {dt_recall:<20.4f}")
print(f"{'F1 Score':<12} {lr_f1:<20.4f} {dt_f1:<20.4f}")
print("="*70)

# Stop Spark session
print("\nStopping Spark session...")
spark.stop()
print("Done!")

