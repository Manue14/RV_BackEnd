import os
import json
class LocalFilesAdapter:
    def __init__(self, root_path):
        self.root_path = root_path
    
    def get_tiendas(self):
        try:
            file_path = os.path.join(self.root_path, 'api', 'top_tiendas.json')
            with open('api/top_tiendas.json', 'r', encoding='utf-8-sig') as file:
                top_tiendas = json.load(file)
            return list(top_tiendas.keys())

        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error leyendo {file_path}: {e}")
            return {'error': str(e)}, 500
        except FileNotFoundError:
            return {'error': 'No se ha podido leer el archivo'}, 404
        
    def get_top_familias(self):
        try:
            file_path = os.path.join(self.root_path, 'api', 'top_familias.json')
            with open(file_path, 'r', encoding='utf-8-sig') as file:
                top_familias = json.load(file)
            return top_familias

        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error leyendo {file_path}: {e}")
            return {'error': str(e)}, 500
        except FileNotFoundError:
            return {'error': 'No se ha podido leer el archivo'}, 404
        
    def get_top_productos(self):
        try:
            file_path = os.path.join(self.root_path, 'api', 'top_productos.json')
            with open(file_path, 'r', encoding='utf-8-sig') as file:
                top_productos = json.load(file)
            return top_productos

        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error leyendo {file_path}: {e}")
            return {'error': str(e)}, 500
        except FileNotFoundError:
            return {'error': 'No se ha podido leer el archivo'}, 404
        
    def get_tienda(self, tienda_id):
        try:
            with open('api/top_tiendas.json', 'r', encoding='utf-8') as file:
                tiendas = json.load(file)
            tienda = tiendas[tienda_id]
            with open('api/familias.json', 'r', encoding='utf-8') as file:
                familias = json.load(file)
            datos_tienda = {}
            datos_tienda["provincia"] = tienda["provincia"]
            datos_tienda["codigo_postal"] = tienda["codigo_postal"]
            datos_tienda["productos"] = dict()
            for key in familias:
                if int(key) in tienda["productos"]:
                    datos_tienda["productos"][key] = familias[key]
            return datos_tienda

        except FileNotFoundError:
            return {'error': 'No se ha podido leer el archivo'}, 404