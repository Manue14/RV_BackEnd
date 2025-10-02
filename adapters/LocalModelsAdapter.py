from modelos import predicciones

class LocalModelsAdapter:

    def predict_by_tienda_familia(self, tienda, familia):
        try:
            return predicciones.predecir_ventas(str(familia), tienda=str(tienda))

        except Exception as e:
            print(e)
            return {'status': 'error', 'message': str(e)}, 400
        
    def predict_by_temporada_familia(self, temporada, familia):
        try:
            return predicciones.predecir_ventas(str(familia), temporada=str(temporada))

        except Exception as e:
            print(e)
            return {'status': 'error', 'message': str(e)}, 400