# Model files

Place your custom PPE YOLO model here:

```text
models/ppe_best.pt
```

It must use this class dictionary:

```python
{0: 'apron', 1: 'gloves', 2: 'hairnet', 3: 'mask'}
```

The app also uses a person/cell-phone YOLO model. By default it loads `yolo11n.pt`, which uses COCO ids:

```text
person = 0
cell phone = 67
```

If you have your own custom person/cell-phone model, place it here and update `.env`:

```text
PERSON_PHONE_MODEL_PATH=models/person_phone.pt
PERSON_CLASS_ID=0
PHONE_CLASS_ID=1
```
