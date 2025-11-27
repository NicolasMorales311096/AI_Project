# Sistema de recomendación básico generado con GitHub Copilot
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

# Datos ficticios para el modelo
data = {
    'edad': [18, 22, 30, 40, 28, 35, 50, 60],
    'categoria_favorita': ['juegos', 'música', 'tech', 'tech', 'juegos', 'música', 'libros', 'libros'],
    'compra_recomendada': [1, 1, 1, 0, 1, 0, 0, 0]
}

df = pd.DataFrame(data)

# Convertir categorías a números
df['categoria_favorita'] = df['categoria_favorita'].astype('category').cat.codes

X = df[['edad', 'categoria_favorita']]
y = df['compra_recomendada']

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Función de recomendación
def recomendar(edad, categoria):
    categorias = ['juegos', 'música', 'tech', 'libros']
    categoria_code = categorias.index(categoria)
    prediccion = model.predict([[edad, categoria_code]])
    return "Recomendado" if prediccion[0] == 1 else "No recomendado"

print(recomendar(25, 'juegos'))
