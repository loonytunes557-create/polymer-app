[app]

# Название вашего приложения
title = Polymer App

# Имя пакета (только латинские буквы, без пробелов)
package.name = polymerapp

# Домен пакета
package.domain = org.test

# Директория с исходным кодом
source.dir = .

# Расширения файлов, включаемых в сборку
source.include_exts = py,png,jpg,kv,atlas,json,ttf

# Версия приложения
version = 0.1

# Библиотеки, нужные приложению (добавьте свои через запятую, если нужны)
requirements = python3,kivy

# Ориентация экрана (portrait, landscape или all)
orientation = portrait

# Полноэкранный режим (1 - да, 0 - нет)
fullscreen = 0

# Разрешения Android (раскомментируйте при необходимости)
#android.permissions = INTERNET

# Версии Android SDK и NDK (исправляет ошибку Aidl и build-tools)
android.api = 33
android.minapi = 21
android.ndk = 25b
android.build_tools = 34.0.0
android.accept_sdk_license = True

# Архитектуры процессоров
android.archs = arm64-v8a, armeabi-v7a

# Разрешить резервное копирование
android.allow_backup = True

[buildozer]

# Уровень детализации логов (2 - подробный вывод)
log_level = 2

# Предупреждать при запуске от root (0 - отключить предупреждение в контейнерах)
warn_on_root = 0
