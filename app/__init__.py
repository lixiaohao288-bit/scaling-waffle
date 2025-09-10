import os
from flask import Flask

class Config:
    TEMPLATES_FOLDER = os.path.join(os.path.dirname(__file__), 'templates')
    STATIC_FOLDER = os.path.join(os.path.dirname(__file__), 'static')

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    app.template_folder = app.config['TEMPLATES_FOLDER']
    app.static_folder = app.config['STATIC_FOLDER']

    return app