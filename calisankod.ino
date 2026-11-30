
#include <Wire.h>
#include <VL53L0X.h>
#include <ctype.h>

// =====================================
// ESP32-S3 MOTOR PINLERI
// =====================================

// SAG MOTORLAR
const int ENA = 15;
const int IN1 = 4;
const int IN2 = 5;

// SOL MOTORLAR
const int ENB = 16;
const int IN3 = 6;
const int IN4 = 7;

// =====================================
// VL53L0X SENSOR PINLERI
// =====================================

const int SDA_PIN = 17;
const int SCL_PIN = 18;

VL53L0X sensor;

// =====================================
// AYARLAR
// =====================================

const int NORMAL_HIZ = 100;
const int YAVAS_HIZ = 65;

const float YAVASLAMA_MESAFESI = 30.0;
const float DURMA_MESAFESI = 20.0;

const unsigned long OLCUM_ARALIGI = 100;
const unsigned long YAZDIRMA_ARALIGI = 500;
const unsigned long MAX_VERI_YASI = 400;

// =====================================
// DEGISKENLER
// =====================================

float mesafeCM = 0;

bool sensorGecerli = false;

char aktifKomut = 'X';
int aktifHiz = 0;

unsigned long sonOlcum = 0;
unsigned long sonGecerliOlcum = 0;
unsigned long sonYazdirma = 0;

// =====================================
// MOTOR DURDURMA
// =====================================

void dur() {

  analogWrite(ENA, 0);
  analogWrite(ENB, 0);

  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);

  aktifKomut = 'X';
  aktifHiz = 0;
}

// =====================================
// SAG MOTOR
// GUNCELLENMIS MOTOR YONU
// =====================================

void sagMotor(int hiz) {

  if (hiz == 0) {
    analogWrite(ENA, 0);
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
    return;
  }

  digitalWrite(IN1, hiz > 0 ? LOW : HIGH);
  digitalWrite(IN2, hiz > 0 ? HIGH : LOW);

  analogWrite(ENA, abs(hiz));
}

// =====================================
// SOL MOTOR
// GUNCELLENMIS MOTOR YONU
// =====================================

void solMotor(int hiz) {

  if (hiz == 0) {
    analogWrite(ENB, 0);
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, LOW);
    return;
  }

  digitalWrite(IN3, hiz > 0 ? HIGH : LOW);
  digitalWrite(IN4, hiz > 0 ? LOW : HIGH);

  analogWrite(ENB, abs(hiz));
}

// =====================================
// HAREKET UYGULA
// A VE D KOMUTLARI DEGISTIRILDI
// =====================================

void hareketUygula(char komut, int hiz) {

  switch (komut) {

    // ILERI
    case 'W':
      solMotor(hiz);
      sagMotor(hiz);
      break;

    // GERI
    case 'S':
      solMotor(-hiz);
      sagMotor(-hiz);
      break;

    // A KOMUTU - GUNCEL
    case 'A':
      solMotor(hiz);
      sagMotor(0);
      break;

    // D KOMUTU - GUNCEL
    case 'D':
      solMotor(0);
      sagMotor(hiz);
      break;

    default:
      dur();
      return;
  }

  aktifKomut = komut;
  aktifHiz = hiz;
}

// =====================================
// SENSOR GUVENLIK KONTROLU
// =====================================

bool sensorGuvenli() {

  if (!sensorGecerli) {
    return false;
  }

  if (millis() - sonGecerliOlcum >
      MAX_VERI_YASI) {
    return false;
  }

  if (mesafeCM <= DURMA_MESAFESI) {
    return false;
  }

  return true;
}

// =====================================
// MESAFEYE GORE HIZ
// =====================================

int uygunHiz() {

  if (mesafeCM <= YAVASLAMA_MESAFESI) {
    return YAVAS_HIZ;
  }

  return NORMAL_HIZ;
}

// =====================================
// VL53L0X MESAFE OLCUMU
// =====================================

void mesafeOlc() {

  uint16_t mesafeMM =
    sensor.readRangeSingleMillimeters();

  bool zamanAsimi = sensor.timeoutOccurred();

  sonOlcum = millis();

  // SENSOR HATASI KONTROLU
  bool gecerli =
    !zamanAsimi &&
    mesafeMM >= 20 &&
    mesafeMM <= 2000;

  if (!gecerli) {

    sensorGecerli = false;

    if (aktifKomut != 'X') {
      dur();

      Serial.println(
        "SENSOR HATASI - ARAC DURDU!"
      );
    }

    Serial.print("GECERSIZ OLCUM: ");
    Serial.print(mesafeMM);

    if (zamanAsimi) {
      Serial.print(" | TIMEOUT");
    }

    Serial.println();
    return;
  }

  // GECERLI MESAFE
  mesafeCM = mesafeMM / 10.0f;

  sensorGecerli = true;
  sonGecerliOlcum = millis();

  // ENGEL ALGILANDI
  if (mesafeCM <= DURMA_MESAFESI) {

    if (aktifKomut != 'X') {

      dur();

      Serial.print("ENGEL ALGILANDI: ");
      Serial.print(mesafeCM, 1);
      Serial.println(" cm - ARAC DURDU!");
    }

    return;
  }

  // ARAC HAREKET EDIYORSA
  // MESAFEYE GORE HIZ GUNCELLE
  if (aktifKomut != 'X') {

    int yeniHiz = uygunHiz();

    if (yeniHiz != aktifHiz) {

      char komut = aktifKomut;

      hareketUygula(komut, yeniHiz);

      Serial.print("HIZ GUNCELLENDI: ");
      Serial.println(yeniHiz);
    }
  }
}

// =====================================
// SETUP
// =====================================

void setup() {

  // MOTOR PINLERINI HAZIRLA
  int pinler[] = {
    ENA, ENB, IN1, IN2, IN3, IN4
  };

  for (int pin : pinler) {
    digitalWrite(pin, LOW);
    pinMode(pin, OUTPUT);
  }

  dur();

  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("======================");
  Serial.println("OTONOM RC ARAC");
  Serial.println("POLOLU VL53L0X");
  Serial.println("MOTOR YONLERI GUNCEL");
  Serial.println("======================");

  // =====================================
  // I2C BASLAT
  // =====================================

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  // =====================================
  // POLOLU SENSOR BASLATMA
  // =====================================

  sensor.setTimeout(500);

  if (!sensor.init()) {

    dur();

    Serial.println(
      "HATA: VL53L0X BASLATILAMADI!"
    );

    Serial.println(
      "MOTORLAR KAPALI!"
    );

    while (true) {
      delay(1000);
    }
  }

  Serial.println("VL53L0X BASLATILDI!");

  // =====================================
  // LONG RANGE AYARLARI
  // =====================================

  sensor.setSignalRateLimit(0.1);

  sensor.setVcselPulsePeriod(
    VL53L0X::VcselPeriodPreRange,
    18
  );

  sensor.setVcselPulsePeriod(
    VL53L0X::VcselPeriodFinalRange,
    14
  );

  sensor.setMeasurementTimingBudget(50000);

  Serial.println("LONG RANGE AKTIF!");

  // =====================================
  // KOMUTLAR
  // =====================================

  Serial.println("----------------------");
  Serial.println("W: ILERI");
  Serial.println("S: GERI");
  Serial.println("A: SOL");
  Serial.println("D: SAG");
  Serial.println("X: DUR");
  Serial.println("----------------------");

  // ILK MESAFE OLCUMU
  mesafeOlc();
}

// =====================================
// ANA DONGU
// =====================================

void loop() {

  // SENSORU OKU
  if (millis() - sonOlcum >=
      OLCUM_ARALIGI) {

    mesafeOlc();
  }

  // SENSOR GUVENLIGI
  if (aktifKomut != 'X' &&
      !sensorGuvenli()) {

    dur();

    Serial.println(
      "GUVENLIK DURUSU!"
    );
  }

  // MESAFE VE MOTOR BILGISI
  if (millis() - sonYazdirma >=
      YAZDIRMA_ARALIGI) {

    sonYazdirma = millis();

    if (sensorGecerli) {

      Serial.print("Mesafe: ");
      Serial.print(mesafeCM, 1);

      Serial.print(" cm | PWM: ");
      Serial.print(aktifHiz);

      Serial.print(" | Komut: ");
      Serial.println(aktifKomut);

    } else {

      Serial.println(
        "SENSOR VERISI GECERSIZ!"
      );
    }
  }

  // =====================================
  // WASD KOMUTLARI
  // =====================================

  if (Serial.available() > 0) {

    char komut = toupper(Serial.read());

    // MANUEL DUR
    if (komut == 'X') {

      dur();

      Serial.println("MANUEL DUR!");
    }

    // HAREKET KOMUTLARI
    else if (
      komut == 'W' ||
      komut == 'S' ||
      komut == 'A' ||
      komut == 'D'
    ) {

      // SENSOR KONTROLU
      if (!sensorGuvenli()) {

        dur();

        Serial.println(
          "HAREKET ENGELLENDI!"
        );

        return;
      }

      int hiz = uygunHiz();

      hareketUygula(komut, hiz);

      Serial.print("HAREKET: ");
      Serial.print(komut);

      Serial.print(" | PWM: ");
      Serial.println(hiz);
    }
  }
}
