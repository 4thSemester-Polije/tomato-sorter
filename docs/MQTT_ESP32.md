# MQTT HiveMQ + ESP32

ESP32 tetap menjalankan protokol UART lama pada 115200 baud. Pesan `READY`, `DETECT`,
`ACK`, `DONE`, dan `ERR` juga diterbitkan sebagai teks yang sama ke MQTT. Perintah
`GRADE,<id>,<A|B|C>` dapat diterima lewat UART maupun topik MQTT. PC memilih satu sumber
`DETECT`/jalur kirim grade agar satu tomat tidak diproses dua kali:

- `communication.transport: serial`: operasi lama lewat UART (bawaan); MQTT dapat tetap
  aktif untuk indikator status Wi-Fi/MQTT dan pemantauan.
- `communication.transport: mqtt`: PC menerima `DETECT` dan mengirim `GRADE` lewat MQTT;
  UART tetap terbuka dan dibaca untuk menjaga kompatibilitas/debug.

Topik untuk prefix `tomato-sorter/ID-UNIK`:

| Topik | Arah | Payload |
|---|---|---|
| `<prefix>/telemetry` | ESP32 -> broker -> PC | Protokol lama, mis. `DETECT,12` |
| `<prefix>/status` | ESP32 -> broker -> PC | JSON retained, mis. `{"wifi_ok":true,"mqtt_ok":true}` |
| `<prefix>/command` | PC/test client -> broker -> ESP32 | `GRADE,12,B` |

Firmware hanya menerima format grade yang valid di topik command; perintah tes servo tidak
diterima lewat MQTT. UART tetap mendukung semua perintah debug lama.

## 1. HiveMQ Public Broker untuk demo

HiveMQ WebSocket Client demo memakai WebSocket, sedangkan ESP32 memakai MQTT/TCP. Keduanya
bisa melihat broker/topik yang sama, tetapi port/protokolnya berbeda.
Port `8884` dengan SSL pada browser adalah WebSocket Secure (WSS), bukan socket MQTT/TCP
yang dipakai `PubSubClient` pada ESP32. Karena itu browser menggunakan port `8884`, sedangkan
ESP32 dan controller Python menggunakan port `1883` tanpa TLS (atau port MQTT/TLS dan CA
yang sesuai). Semua klien harus menunjuk ke broker yang sama. Pada konfigurasi ini gunakan
host `mqtt-dashboard.com` di WebSocket Client, firmware, dan controller.

1. Pada firmware, salin `firmware/tomato_sorter/secrets.example.h` menjadi
   `firmware/tomato_sorter/secrets.h`. Isi `WIFI_SSID` dan `WIFI_PASSWORD`, lalu tetapkan
   `MQTT_TOPIC_PREFIX` ke prefix unik, misalnya `tomato-sorter/ujian-esp32-7f3a`.
2. Pada root proyek, buat/ubah `config.local.yaml` (file ini diabaikan Git):

   ```yaml
   communication:
     transport: mqtt
   mqtt:
     enabled: true
     host: mqtt-dashboard.com
     port: 1883
     username: ""
     password: ""
     tls: false
     topic_prefix: tomato-sorter/ujian-esp32-7f3a
     client_id: tomato-sorter-pc-ujian
   ```

   Prefix pada kedua file harus persis sama. Jangan commit SSID/password atau kredensial
   broker. Bila memakai UART sebagai jalur utama, ubah `transport` menjadi `serial`; status
   MQTT tetap muncul selama `mqtt.enabled` true.
3. Pasang library Arduino `PubSubClient` (oleh Nick O'Leary) melalui Library Manager, pilih
   board ESP32 yang sesuai, dan unggah `firmware/tomato_sorter/tomato_sorter.ino`.
4. Instal dependensi Python setelah mengubah konfigurasi proyek:

   ```powershell
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```

5. Di HiveMQ WebSocket Client, masukkan:
   - Host: `mqtt-dashboard.com`
   - Port: `8884`
   - Path: `/mqtt`
   - SSL: aktif
   - Client ID: ID berbeda dari PC dan ESP32
   - Username/password: kosong
   - Clean Session: aktif
   - Last-Will: kosong
6. Connect, lalu subscribe ke `<prefix>/#` dengan QoS 0. Setelah ESP32 online, status dan
   pesan `READY` terlihat di klien. Firmware menerbitkan ulang `READY` setelah koneksi MQTT
   berhasil; pesan boot UART yang terjadi sebelum broker tersambung tidak dapat diterima MQTT.

Broker publik bersifat anonim dan topiknya dapat dibaca/ditulis pengguna lain. Gunakan hanya
untuk demo yang diawasi, jangan kirim data sensitif, jangan pakai prefix umum, dan lepaskan
beban/posisikan tangan jauh dari mekanisme saat menguji. Prefix yang sulit ditebak bukan
pengganti autentikasi/ACL.

## 2. HiveMQ Cloud (TLS dan autentikasi)

Gunakan host, port, username, dan password dari detail cluster HiveMQ Cloud. Biasanya port
MQTT TLS adalah `8883`; gunakan `tls: true` di `config.local.yaml` dan `MQTT_TLS 1` pada
`secrets.h`. Salin sertifikat CA root yang dipercaya untuk endpoint tersebut ke konstanta
`MQTT_ROOT_CA` di `secrets.h` sebagai string PEM C++ multiline. Firmware menolak koneksi TLS
bila CA kosong; verifikasi sertifikat tidak dimatikan. Kredensial jangan dimasukkan ke Git.

HiveMQ Cloud harus menyediakan ACL agar PC dan ESP32 dapat publish/subscribe ke tiga topik
di atas. Sesuaikan izin topik pada cluster bila memakai ACL.

## 3. Menjalankan seluruh sistem

Buka tiga terminal PowerShell pada root proyek:

```powershell
# Terminal 1: API klasifikasi (jika config.yaml ml.api_url aktif)
python -m uvicorn ml.api:app --host 127.0.0.1 --port 9000
```

```powershell
# Terminal 2: dashboard
python -m dashboard
```

```powershell
# Terminal 3: controller, kamera, serial, MQTT
python -m controller.main
```

Jika proyek memakai model lokal/API, jalankan seperti biasa. Pastikan port `COM` di
`config.yaml`/`config.local.yaml` benar dan port tersebut tidak dibuka Arduino Serial Monitor
bersamaan dengan controller. Saat dashboard terbuka, indikator `Wi-Fi` dan `MQTT` akan
menjadi `OK` setelah controller menerima status ESP32. `-` berarti status belum diterima;
`MQTT -` dapat pula berarti broker belum aktif/terhubung. Di mode `mqtt`, `Serial OK` tetap
ditampilkan karena UART masih terhubung.

## 4. Uji dari HiveMQ WebSocket Client

1. Pastikan `transport: mqtt`, broker dan prefix cocok, lalu jalankan ESP32 dan PC controller.
2. Subscribe `<prefix>/telemetry` dan `<prefix>/status`. Pastikan status menunjukkan
   `wifi_ok: true` dan `mqtt_ok: true`, kemudian pesan `READY`.
3. Letakkan tomat pada sensor. Catat ID dari payload `DETECT,<id>` dan pastikan dashboard
   menampilkan proses klasifikasi.
4. Untuk uji perintah manual, saat firmware sedang `MENUNGGU_GRADE`, publish ke
   `<prefix>/command` payload `GRADE,<id>,B` (pakai ID `DETECT` yang baru saja diterima,
   grade `A`, `B`, atau `C`). Pastikan `ACK,<id>` lalu `DONE,<id>,B` muncul. Dalam uji sistem
   penuh, PC controller yang menerbitkan perintah grade; jangan publish perintah kedua untuk
   ID yang sama.
5. Pastikan serial monitor tidak digunakan bersamaan karena controller membuka port serial.
   Untuk melihat log UART, hentikan controller dahulu, buka Serial Monitor 115200, kemudian
   restart controller sebelum uji siklus penuh.

## 5. Uji UART lama dan pemulihan

Untuk membuktikan kompatibilitas jalur lama, ubah `communication.transport: serial`, tetap
biarkan `mqtt.enabled: true`, lalu restart controller. Siklus `DETECT -> GRADE -> ACK -> DONE`
harus tetap berjalan lewat UART, sedangkan topik MQTT tetap menampilkan telemetry/status.
Untuk kembali ke mode MQTT, pilih `transport: mqtt` dan restart controller. Firmware menerima
grade dari salah satu jalur dan menolak ID yang bukan ID tomat yang sedang ditunggu.

Jika Wi-Fi terputus, ESP32 mencoba koneksi kembali dan broker menerima Last-Will retained
`wifi_ok:false, mqtt_ok:false` saat koneksi MQTT dinyatakan putus. Periksa Serial Monitor
untuk pesan `# MQTT ...` setelah menghentikan controller. Jika grade tidak masuk, periksa
kesamaan host/port, TLS, kredensial, topic prefix, koneksi Wi-Fi 2.4 GHz, serta ID pada
payload. `GRADE_TIMEOUT` berarti firmware tidak menerima command sebelum batas waktunya;
gunakan transpor yang sama pada controller dan pastikan klasifikasi selesai dalam batas waktu.

## Batas uji perangkat keras

MQTT tidak mengubah waktu gerak motor/servo, penentuan grade, atau keterbatasan `DONE`:
`DONE` tetap berarti waktu tempuh selesai, bukan sensor wadah mengonfirmasi tomat. Uji tanpa
beban terlebih dahulu, siapkan tombol putus daya, dan kalibrasi `WAKTU_TEMPUH_*` serta
`WAKTU_TUNGGU_GRADE` sesuai alat nyata.
