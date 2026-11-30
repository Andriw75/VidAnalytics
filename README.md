# VidAnalytics

Detector de objetos YOLO que se ejecuta completamente en el navegador usando **LiteRT.js** (Google's on-device AI runtime). No se envía nada a ningún servidor — todo corre localmente con aceleración WASM/WebGPU.

![demo](assets/demo.gif)

## Cómo usar

```bash
npm install
npm start
```

1. Espera a que cargue el modelo (`yolo26n.tflite`)
2. Selecciona una imagen
3. Presiona **Inferencia**
4. Los objetos detectados aparecen con bounding boxes y etiquetas

## Modelo

El repositorio no incluye los pesos. La app busca `/models/models.json` y los
`.tflite` dentro de `public/models/`:

```bash
cp public/models/models.example.json public/models/models.json
# copiá yolo26n.tflite en public/models/
```

Ajustá el manifiesto si usás otro modelo. Ver `public/models/README.md`.

## Licencia

MIT. Ver [`LICENSE`](LICENSE). Los modelos YOLO conservan su propia licencia
(Ultralytics suele usar AGPL-3.0); revisala antes de redistribuirlos.
