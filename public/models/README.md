# Modelos

Esta carpeta es la que consume la app en `/models/`.

1. Copiá `models.example.json` como `models.json`.
2. Colocá los `.tflite` junto a ese archivo.
3. Ajustá `file`, `label`, `task`, `imageSize` y `classCount` según el modelo.

Ejemplo:

```text
public/models/
├── models.json
└── yolo26n.tflite
```

`models.json` y los `.tflite` no se versionan: los modelos pesan varios MB y
pueden tener licencias distintas a la del código. Ver el README principal.
