# Measured results

## Accuracy by model and condition

| model | condition | accuracy | macro F1 | macro precision | macro recall | n |
|---|---|---|---|---|---|---|
| cnn | clean | 0.9232 | 0.9223 | 0.9212 | 0.9276 | 2838 |
| cnn | lighting | 0.8968 | 0.8960 | 0.8962 | 0.9025 | 2838 |
| cnn | background | 0.7665 | 0.7367 | 0.7880 | 0.7505 | 2758 |
| logreg | clean | 0.8048 | 0.8028 | 0.8012 | 0.8093 | 2838 |
| logreg | lighting | 0.4951 | 0.5104 | 0.5559 | 0.4957 | 2838 |
| logreg | background | 0.1461 | 0.1150 | 0.2362 | 0.1341 | 2758 |
| knn | clean | 0.6892 | 0.6867 | 0.7000 | 0.6995 | 2838 |
| knn | lighting | 0.4619 | 0.4654 | 0.4932 | 0.4652 | 2838 |
| knn | background | 0.1084 | 0.0818 | 0.1176 | 0.0995 | 2758 |

## Per-class scores, CNN on the test split

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| `Apple___Apple_scab` | 0.960 | 0.900 | 0.929 | 80 |
| `Apple___Black_rot` | 0.962 | 0.950 | 0.956 | 80 |
| `Apple___Cedar_apple_rust` | 0.891 | 1.000 | 0.943 | 41 |
| `Apple___healthy` | 0.960 | 0.900 | 0.929 | 80 |
| `Blueberry___healthy` | 0.963 | 0.988 | 0.975 | 80 |
| `Cherry_(including_sour)___Powdery_mildew` | 0.963 | 0.975 | 0.969 | 80 |
| `Cherry_(including_sour)___healthy` | 1.000 | 0.988 | 0.994 | 80 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 0.910 | 0.792 | 0.847 | 77 |
| `Corn_(maize)___Common_rust_` | 0.987 | 0.925 | 0.955 | 80 |
| `Corn_(maize)___Northern_Leaf_Blight` | 0.804 | 0.925 | 0.860 | 80 |
| `Corn_(maize)___healthy` | 0.930 | 1.000 | 0.964 | 80 |
| `Grape___Black_rot` | 0.988 | 1.000 | 0.994 | 80 |
| `Grape___Esca_(Black_Measles)` | 0.988 | 0.988 | 0.988 | 80 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 0.988 | 0.988 | 0.988 | 80 |
| `Grape___healthy` | 0.940 | 1.000 | 0.969 | 63 |
| `Orange___Haunglongbing_(Citrus_greening)` | 0.964 | 1.000 | 0.982 | 80 |
| `Peach___Bacterial_spot` | 0.986 | 0.912 | 0.948 | 80 |
| `Peach___healthy` | 0.871 | 1.000 | 0.931 | 54 |
| `Pepper,_bell___Bacterial_spot` | 0.987 | 0.950 | 0.968 | 80 |
| `Pepper,_bell___healthy` | 0.952 | 0.988 | 0.969 | 80 |
| `Potato___Early_blight` | 0.976 | 1.000 | 0.988 | 80 |
| `Potato___Late_blight` | 0.877 | 0.887 | 0.882 | 80 |
| `Potato___healthy` | 0.793 | 1.000 | 0.885 | 23 |
| `Raspberry___healthy` | 0.982 | 1.000 | 0.991 | 56 |
| `Soybean___healthy` | 0.938 | 0.950 | 0.944 | 80 |
| `Squash___Powdery_mildew` | 0.976 | 1.000 | 0.988 | 80 |
| `Strawberry___Leaf_scorch` | 0.963 | 0.975 | 0.969 | 80 |
| `Strawberry___healthy` | 1.000 | 0.985 | 0.993 | 68 |
| `Tomato___Bacterial_spot` | 0.929 | 0.812 | 0.867 | 80 |
| `Tomato___Early_blight` | 0.846 | 0.688 | 0.759 | 80 |
| `Tomato___Late_blight` | 0.762 | 0.600 | 0.671 | 80 |
| `Tomato___Leaf_Mold` | 0.889 | 0.900 | 0.894 | 80 |
| `Tomato___Septoria_leaf_spot` | 0.667 | 0.750 | 0.706 | 80 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 0.953 | 0.762 | 0.847 | 80 |
| `Tomato___Target_Spot` | 0.788 | 0.838 | 0.812 | 80 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 0.929 | 0.988 | 0.958 | 80 |
| `Tomato___Tomato_mosaic_virus` | 0.803 | 0.946 | 0.869 | 56 |
| `Tomato___healthy` | 0.941 | 1.000 | 0.970 | 80 |

## Region probes (logistic regression on colour/texture descriptors)

Chance accuracy is 1/38 = 0.0263.

| region | accuracy | macro F1 | n |
|---|---|---|---|
| leaf | 0.7009 | 0.6839 | 2758 |
| background | 0.4689 | 0.4411 | 2670 |

