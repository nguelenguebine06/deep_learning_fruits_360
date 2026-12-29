# Classification de fruits (Fruits-360)

Reconnaissance de six fruits à partir d’images : Apple, Banana, Orange, Tomato, Strawberry, Pear.

![statics/image_fruits.png](statics/image_fruits.png)

Données : Fruits-360, images 100 × 100.

Les trois notebooks :

| Ordre | Notebook                     | Rôle                                                   |
|-------|-------------------------------|--------------------------------------------------------|
| 1     | Analyse_images_SVM.ipynb      | Analyse des images, extraction de caractéristiques, SVM |
| 2     | Analyse_aléatoire.ipynb       | Deep learning avec découpage aléatoire                |
| 3     | Analyse_par_variétés.ipynb    | Deep learning avec découpage par variétés             |

1. Analyse des images et SVM

Analyse : couleur (RGB, HSV), forme (silhouettes, circularité) et texture (LBP).

- Analyse chromatique (Background)

![img_6.png](statics/img_6.png)

- Analyse chromatique (foreground)

![img_7.png](statics/img_7.png)

- Visualisation des silhouettes

![img_8.png](statics/img_8.png)

- Analyse morphologique

![img_9.png](statics/img_9.png)

- Corrélations morphologiques

![img_10.png](statics/img_10.png)

- Analyse texture

![statics/texture.png](statics/texture.png)

- Analyse quantitative de la texture

![img_11.png](statics/img_11.png)

Caractéristiques : HSV, LBP et HOG, soit 7 022 valeurs par image.

SVM (noyau RBF) :

Variante	Macro-F1 test	Accuracy test
Avec fond (retenue en validation)	0,957	95,6 %
Sans fond	0,958	95,6 %

Ce notebook contient aussi du code CNN et transfert d’apprentissage, sans résultats enregistrés.

2. Analyse aléatoire

![img.png](statics/img.png)

Les images d’entraînement et de validation sont tirées au hasard dans les mêmes dossiers. 

Modèles comparés : MLP, CNN, VGG16, ResNet50.

La validation atteint 100 %, un score surestimé : des vues presque identiques d’un même fruit se retrouvent des deux côtés. Les résultats avec augmentation et VGG16 sont aussi faussés par un EarlyStopping partagé entre les entraînements.

3. Analyse par variétés

![img.png](statics/img_15.png)![img_1.png](statics/img_1.png)

Des variétés entières sont réservées à la validation et au test : le modèle est évalué sur des variétés jamais vues.

![img_2.png](statics/img_2.png)

Modèle	Accuracy validation	Macro-F1 validation
MLP	73,3 %	0,691
Meilleur CNN (8 convolutions)	75,8 %	0,678
VGG16 fine-tuné	84,2 %	0,878
ResNet50 fine-tuné	86,1 %	0,887

Test final : accuracy 83,8 %, Macro-F1 0,895.

PCA et t-SNE : ces projections des caractéristiques apprises par les CNN montrent qu’Orange se sépare assez bien, alors qu’Apple, Pear et Tomato restent dispersés.
![img_3.png](statics/img_3.png)

En effectuant plusieurs tests : 

![img_5.png](statics/img_5.png)

Les notebooks 1 et 2 testent des variétés déjà vues à l’entraînement. Leurs scores ne sont donc pas comparables à ceux du notebook 3.

## Application

L’application Gradio utilise le modèle du notebook 3, best_fruits360_model.keras, à placer à côté de app.py.

'''
bash
pip install -r requirements.txt
python app.py

Elle s’ouvre sur http://localhost:7860.

![img_4.png](statics/img_4.png)

## Limites
- Une seule répartition des variétés a été testée.
- Les photos réelles à fond complexe sont plus difficiles.
- Un fruit hors des six classes reçoit quand même l’une de ces étiquettes.