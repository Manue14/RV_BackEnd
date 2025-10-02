class PredictionService:
    def __init__(self, adpater):
        self.adapter = adpater

    def predict_by_tienda_familia(self, tienda, familia):
        return self.adapter.predict_by_tienda_familia(tienda, familia)
    
    def predict_by_temporada_familia(self, temporada, familia):
        return self.adapter.predict_by_temporada_familia(temporada, familia)
