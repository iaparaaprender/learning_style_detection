# Learning Style Detection

This project detects students' learning styles based on their interactions in Moodle.  

It uses data from the following sources:

- **mdl_logstore_standard_log** – User interaction logs.

- **page_resources** – Page resource metadata.

- **scorm_resources** – SCORM package resource data.

- **mdl_user** – User information.

## Training the Model

The training script processes Moodle logs, resource mappings, and user information, then trains a clustering model to identify learning styles.

```bash
python ./src/training.py --frequency 8
```
- `--frequency` specifies the frequency of the time session.

The trained model is saved by default as `models/model.pkl.`

## Running Inference

The `inference.py` script predicts students’ learning styles based on their latest N days of interactions stored in MongoDB.

```bash
python ./src/inference.py --days 3
```
- `--days` specifies how many days back to fetch logs.

## API Service

The project also includes a simple Flask service to query a user's learning style.

```bash
python ./src/app.py --port 5000
```
- `--port` specifies the port of web service.

You can also run it over HTTPS by providing a valid certificate and private key:

You can also run the API over HTTPS by providing a valid certificate and private key in PEM format:

```bash
python ./src/app.py --cert path/to/cert.pem --key path/to/key.pem
```

## Requirements

Install the dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```