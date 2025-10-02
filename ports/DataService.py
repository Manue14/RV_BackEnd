class DataService:
    def __init__(self, adapter):
        self.adapter = adapter

    def get_tiendas(self):
        return self.adapter.get_tiendas()
    
    def get_top_familias(self):
        return self.adapter.get_top_familias()
    
    def get_top_productos(self):
        return self.adapter.get_top_productos()
    
    def get_tienda(self, tienda_id):
        return self.adapter.get_tienda(tienda_id)