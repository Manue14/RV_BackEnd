from flask import Flask, request
from flask_cors import CORS
from adapters import LocalFilesAdapter, LocalModelsAdapter
from ports import DataService, PredictionService
app = Flask(__name__)
CORS(
    app,
    resources={ r"/*": { "origins": "*" } },
    supports_credentials=False
)

data_adapter = LocalFilesAdapter.LocalFilesAdapter(app.root_path)
prediction_adpater = LocalModelsAdapter.LocalModelsAdapter()
data_service = DataService.DataService(data_adapter)
prediction_service = PredictionService.PredictionService(prediction_adpater)

@app.get('/tiendas')
def get_tiendas():
    return data_service.get_tiendas()
    
@app.get('/top_familias')
def get_top_familias():
    return data_service.get_top_familias()
    
@app.get('/top_productos')
def get_top_productos():
    return data_service.get_top_productos()

@app.get('/datos_tienda')
def get_tienda():
    tienda_id = request.args.get("idTienda")
    return data_service.get_tienda(tienda_id)

@app.get("/predict_by_tienda")
def predict_by_tienda():
    tienda = request.args.get("tienda")
    familia = request.args.get("familia")
    return prediction_service.predict_by_tienda_familia(tienda, familia)
    
@app.get("/predict_by_temporada")
def predict_by_temporada():
    temporada = request.args.get("temporada")
    familia = request.args.get("familia")
    return prediction_service.predict_by_temporada_familia(temporada, familia)