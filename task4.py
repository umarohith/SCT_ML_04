import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

class HandGestureRecognizer:
    def __init__(self, img_size=(64, 64), num_classes=10):
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        self.class_names = [
            'thumbs_up', 'peace', 'ok', 'fist', 'open_palm', 
            'pointing', 'rock', 'spiderman', 'three', 'four'
        ]
        self.scaler = StandardScaler()
        self.pca = None
        self.best_model = None
        
    def create_synthetic_dataset(self, num_samples_per_class=100):
        """
        Create a complete synthetic hand gesture dataset
        """
        print("🛠️ Creating synthetic hand gesture dataset...")
        
        images = []
        labels = []
        
        for class_idx, gesture_name in enumerate(self.class_names):
            print(f"   Creating {num_samples_per_class} samples for {gesture_name}...")
            for i in range(num_samples_per_class):
                img = self._generate_synthetic_gesture(gesture_name, i)
                images.append(img)
                labels.append(class_idx)
        
        print(f"✅ Created dataset with {len(images)} samples across {len(self.class_names)} classes")
        return np.array(images), np.array(labels)
    
    def _generate_synthetic_gesture(self, gesture_name, variation):
        """
        Generate realistic synthetic hand gesture images
        """
        img = np.ones((self.img_size[0], self.img_size[1], 3))
        
        for i in range(3):
            gradient = np.linspace(0.8, 1.0, self.img_size[0])
            img[:, :, i] = gradient[:, np.newaxis]
        
        center_x, center_y = self.img_size[1] // 2, self.img_size[0] // 2
        palm_radius = 20
        
        
        for y in range(self.img_size[0]):
            for x in range(self.img_size[1]):
                
                dx = (x - center_x) / palm_radius
                dy = (y - center_y) / (palm_radius * 1.2)
                if dx*dx + dy*dy <= 1:
                    img[y, x] = [0.6, 0.6, 0.6]  
        
        if gesture_name == 'thumbs_up':
            angle = np.radians(45 + variation % 20)
            length = 25 + variation % 10
            end_x = center_x + int(length * np.cos(angle))
            end_y = center_y - int(length * np.sin(angle))
            self._draw_line(img, center_x + 5, center_y - 5, end_x, end_y, [0.6, 0.6, 0.6], 4)
            
        elif gesture_name == 'peace':
            spread = 15 + (variation % 10)
            self._draw_line(img, center_x - spread//2, center_y, center_x - spread//2, center_y - 35, [0.6, 0.6, 0.6], 3)
            self._draw_line(img, center_x + spread//2, center_y, center_x + spread//2, center_y - 35, [0.6, 0.6, 0.6], 3)
            
        elif gesture_name == 'ok':
            circle_size = 10 + variation % 5
            ok_x, ok_y = center_x + 20, center_y - 15
            for y in range(self.img_size[0]):
                for x in range(self.img_size[1]):
                    if (x - ok_x)**2 + (y - ok_y)**2 <= circle_size**2:
                        img[y, x] = [0.6, 0.6, 0.6]
            
        elif gesture_name == 'fist':
            pass
            
        elif gesture_name == 'open_palm':
            for i, angle in enumerate([-60, -30, 0, 30, 60]):
                length = 30 + (variation + i) % 10
                end_x = center_x + int(length * np.sin(np.radians(angle)))
                end_y = center_y - int(length * np.cos(np.radians(angle)))
                self._draw_line(img, center_x, center_y, end_x, end_y, [0.6, 0.6, 0.6], 3)
        
        img += np.random.normal(0, 0.02, img.shape)
        img = np.clip(img, 0, 1)
        
        return img.flatten()
    
    def _draw_line(self, img, x1, y1, x2, y2, color, thickness):
        """
        Draw an anti-aliased line
        """
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        steps = max(dx, dy)
        
        if steps == 0:
            return
            
        for i in range(steps + 1):
            x = int(x1 + (x2 - x1) * i / steps)
            y = int(y1 + (y2 - y1) * i / steps)
            
            
            for dy in range(-thickness, thickness + 1):
                for dx in range(-thickness, thickness + 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < img.shape[0] and 0 <= nx < img.shape[1]:
                        
                        distance = np.sqrt(dx*dx + dy*dy)
                        if distance <= thickness:
                            alpha = 1.0 - (distance / thickness) * 0.5
                            img[ny, nx] = img[ny, nx] * (1 - alpha) + np.array(color) * alpha
    
    def extract_features(self, images):
        """
        Extract features using PCA for dimensionality reduction
        """
        if len(images) == 0:
            return np.array([])
            
        print("🔍 Extracting features with PCA...")
        
       
        images_scaled = self.scaler.fit_transform(images)
        
       
        n_components = min(50, len(images) - 1, images.shape[1])
        self.pca = PCA(n_components=n_components, random_state=42)
        features = self.pca.fit_transform(images_scaled)
        
        print(f"   Original shape: {images.shape}")
        print(f"   Reduced shape: {features.shape}")
        print(f"   Explained variance: {self.pca.explained_variance_ratio_.sum():.3f}")
        
        return features
    
    def train_models(self, X_train, y_train):
        """
        Train multiple models and select the best one
        """
        print("🤖 Training multiple models...")
        
        models = {
            'SVM': SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42)
        }
        
        best_score = 0
        best_model_name = ''
        
        print("📊 Cross-validation results:")
        print("-" * 40)
        
        for name, model in models.items():
            scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            
            print(f"   {name:20} : {mean_score:.3f} ± {std_score:.3f}")
            
            if mean_score > best_score:
                best_score = mean_score
                best_model_name = name
                self.best_model = model
        
        print("-" * 40)
        print(f"🏆 Best model: {best_model_name} (Accuracy: {best_score:.3f})")
        
        
        print(f"🚀 Training {best_model_name} on full dataset...")
        self.best_model.fit(X_train, y_train)
        
        
        train_pred = self.best_model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        print(f"📈 Training Accuracy: {train_accuracy:.3f}")
        
        return self.best_model
    
    def evaluate(self, X_test, y_test):
        """
        Comprehensive model evaluation
        """
        if self.best_model is None:
            print("❌ Model not trained yet!")
            return None
        
       
        y_pred = self.best_model.predict(X_test)
        y_pred_proba = self.best_model.predict_proba(X_test) if hasattr(self.best_model, "predict_proba") else None
        
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        print("\n🎯 Model Performance Metrics:")
        print("=" * 50)
        print(f"   Accuracy  : {accuracy:.4f}")
        print(f"   Precision : {precision:.4f}")
        print(f"   Recall    : {recall:.4f}")
        print(f"   F1-Score  : {f1:.4f}")
        print("=" * 50)
        
        
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=self.class_names, zero_division=0))
        
       
        self._plot_confusion_matrix(y_test, y_pred)
        
        return accuracy, y_pred
    
    def _plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot beautiful confusion matrix
        """
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names,
                   cbar_kws={'shrink': 0.8})
        plt.title('Confusion Matrix - Hand Gesture Recognition', fontsize=16, pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    def visualize_samples(self, X, y, num_samples=8):
        """
        Visualize sample images from the dataset
        """
        
        if len(X.shape) == 2 and X.shape[1] == self.img_size[0] * self.img_size[1] * 3:
            images = X.reshape(-1, self.img_size[0], self.img_size[1], 3)
        else:
            print("❌ Cannot visualize - features are not in image format")
            return
       
        indices = np.random.choice(len(images), min(num_samples, len(images)), replace=False)
        
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.flatten()
        
        for i, idx in enumerate(indices):
            axes[i].imshow(images[idx])
            axes[i].set_title(f'{self.class_names[y[idx]]}')
            axes[i].axis('off')
        
        plt.suptitle('Sample Hand Gestures from Dataset', fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def predict_gesture(self, features):
        """
        Predict gesture from feature vector
        """
        if self.best_model is None:
            print("❌ Model not trained yet!")
            return None
        
        prediction = self.best_model.predict([features])
        class_idx = prediction[0]
        confidence = 1.0
        
        if hasattr(self.best_model, "predict_proba"):
            proba = self.best_model.predict_proba([features])[0]
            confidence = proba[class_idx]
        
        return self.class_names[class_idx], confidence
    
    def demonstrate_predictions(self, X_test, y_test, num_samples=5):
        """
        Demonstrate predictions on test samples
        """
        print("\n🔍 Demonstration Predictions:")
        print("=" * 50)
        
        indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False)
        
        for i, idx in enumerate(indices):
            true_label = self.class_names[y_test[idx]]
            pred_label, confidence = self.predict_gesture(X_test[idx])
            
            status = "✅" if true_label == pred_label else "❌"
            print(f"{status} Sample {i+1}:")
            print(f"   True: {true_label}")
            print(f"   Pred: {pred_label}")
            print(f"   Conf: {confidence:.3f}")
            print()

def main():
    """
    Main function to run hand gesture recognition
    """
    print("🤖 Hand Gesture Recognition System")
    print("=" * 50)
    
    
    recognizer = HandGestureRecognizer(img_size=(64, 64), num_classes=10)
    
    
    print("📦 Creating dataset...")
    X, y = recognizer.create_synthetic_dataset(num_samples_per_class=80)
    
    
    print("\n👀 Visualizing sample gestures...")
    recognizer.visualize_samples(X, y)
    
   
    X_features = recognizer.extract_features(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total samples: {len(X)}")
    print(f"   Training set: {len(X_train)}")
    print(f"   Test set: {len(X_test)}")
    print(f"   Number of classes: {len(recognizer.class_names)}")
    
    recognizer.train_models(X_train, y_train)
    
    accuracy, y_pred = recognizer.evaluate(X_test, y_test)
    
    recognizer.demonstrate_predictions(X_test, y_test)
    
    print(f"🎉 Final Model Accuracy: {accuracy:.2%}")
    print("✨ Hand gesture recognition model trained successfully!")

if __name__ == "__main__":
    main()