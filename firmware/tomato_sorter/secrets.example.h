#pragma once

#define WIFI_SSID "NAMA_WIFI"
#define WIFI_PASSWORD "PASSWORD_WIFI"

// HiveMQ Public Broker default. Untuk HiveMQ Cloud, isi host, port, username,
// password, aktifkan MQTT_TLS, dan tambahkan sertifikat CA broker di MQTT_ROOT_CA.
#define MQTT_HOST "mqtt-dashboard.com"
#define MQTT_PORT 1883
#define MQTT_USERNAME ""
#define MQTT_PASSWORD ""
#define MQTT_TLS 0
#define MQTT_ROOT_CA ""

// Harus sama dengan mqtt.topic_prefix di config.local.yaml.
// Ganti dengan ID acak yang unik; broker publik tidak menyediakan ACL.
#define MQTT_TOPIC_PREFIX "tomato-sorter/ganti-dengan-id-unik"
