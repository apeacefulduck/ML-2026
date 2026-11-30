#include <Wire.h>
#include <VL53L0X.h>
#include <ctype.h>

// =====================================
// ESP32-S3 MOTOR PINLERI (calisankod.ino referansli)
// =====================================
// Not: calisankod.ino'da 'A' (sola donus) solMotor(hiz), sagMotor(0) calistirdigi icin
// ENA/IN1/IN2 fiziksel SOL grubu, ENB/IN3/IN4 fiziksel SAG grubudur.

// ENA / IN1 / IN2 (calisankod.ino: sagMotor -> fiziksel SOL tekerler)
const int ENA = 15;
const int IN1 = 4;
const int IN2 = 5;

// ENB / IN3 / IN4 (calisankod.ino: solMotor -> fiziksel SAG tekerler)
const int ENB = 16;
const int IN3 = 6;
const int IN4 = 7;

// =====================================
// VL53L0X SENSOR PINLERI (POLOLU)
// =====================================
const int SDA_PIN = 17;
const int SCL_PIN = 18;
VL53L0X sensor;

// =====================================
// AYARLAR
// =====================================
const int NORMAL_HIZ = 100;
const int YAVAS_HIZ = 65;
const int KALKIS_HIZ = 85;
const unsigned long KALKIS_SURE_MS = 65;

const float YAVASLAMA_MESAFESI = 35.0;
const float DURMA_MESAFESI = 23.0;

const unsigned long OLCUM_ARALIGI = 100;
const unsigned long YAZDIRMA_ARALIGI = 500;
const unsigned long MAX_VERI_YASI = 400;
const unsigned long KOMUT_TIMEOUT_MS = 500;  // Jetson baglantisi kesilirse dur

// =====================================
// DEGISKENLER
// =====================================
float mesafeCM = 0;
bool sensorGecerli = false;

char aktifKomut = 'X';
int aktifSolPWM = 0;
int aktifSagPWM = 0;
int istenenSolPWM = 0;
int istenenSagPWM = 0;

unsigned long sonOlcum = 0;
unsigned long sonGecerliOlcum = 0;
unsigned long sonYazdirma = 0;
unsigned long sonKomutZamani = 0;

String seriSatir = "";

void dur() {
  analogWrite(ENA, 0);
  analogWrite(ENB, 0);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);

  aktifKomut = 'X';
  aktifSolPWM = 0;
  aktifSagPWM = 0;
  istenenSolPWM = 0;
  istenenSagPWM = 0;
}

// calisankod.ino sagMotor() polaritesi (fiziksel SOL teker grubu)
void kanalASur(int hiz) {
  hiz = constrain(hiz, -255, 255);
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

// calisankod.ino solMotor() polaritesi (fiziksel SAG teker grubu)
void kanalBSur(int hiz) {
  hiz = constrain(hiz, -255, 255);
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

// Jetson'dan gelen (fiziksel_sol, fiziksel_sag) PWM'ini dogru kanallara yonlendir
void fizikselMotorSur(int fizikselSol, int fizikselSag) {
  kanalASur(fizikselSol);
  kanalBSur(fizikselSag);
}

bool sensorGuvenli() {
  if (!sensorGecerli) return false;
  if (millis() - sonGecerliOlcum > MAX_VERI_YASI) return false;
  if (mesafeCM <= DURMA_MESAFESI) return false;
  return true;
}

int mesafeyeGoreOlcekle(int pwm) {
  if (mesafeCM <= YAVASLAMA_MESAFESI) {
    return (int)roundf(pwm * ((float)YAVAS_HIZ / (float)NORMAL_HIZ));
  }
  return pwm;
}

void pwmUygula(char komutEtiketi, int solHedef, int sagHedef) {
  istenenSolPWM = constrain(solHedef, -255, 255);
  istenenSagPWM = constrain(sagHedef, -255, 255);

  if (istenenSolPWM == 0 && istenenSagPWM == 0) {
    dur();
    return;
  }

  int sol = mesafeyeGoreOlcekle(istenenSolPWM);
  int sag = mesafeyeGoreOlcekle(istenenSagPWM);

  // Durur halden dusuk PWM kalkisinda kisa statik surtunme yenme darbesi
  if (aktifSolPWM == 0 && aktifSagPWM == 0) {
    int kSol = (sol > 0 && sol < KALKIS_HIZ) ? KALKIS_HIZ : ((sol < 0 && -sol < KALKIS_HIZ) ? -KALKIS_HIZ : sol);
    int kSag = (sag > 0 && sag < KALKIS_HIZ) ? KALKIS_HIZ : ((sag < 0 && -sag < KALKIS_HIZ) ? -KALKIS_HIZ : sag);
    if (kSol != sol || kSag != sag) {
      fizikselMotorSur(kSol, kSag);
      delay(KALKIS_SURE_MS);
    }
  }

  fizikselMotorSur(sol, sag);

  aktifKomut = komutEtiketi;
  aktifSolPWM = sol;
  aktifSagPWM = sag;
}

void mesafeOlc() {
  uint16_t mesafeMM = sensor.readRangeSingleMillimeters();
  bool zamanAsimi = sensor.timeoutOccurred();
  sonOlcum = millis();

  // Sadece I2C timeout veya <20mm hatalidir; >2000mm (orn: 8190mm) onumuz acik demektir.
  bool gecerli = !zamanAsimi && mesafeMM >= 20;

  if (!gecerli) {
    sensorGecerli = false;
    if (aktifKomut != 'X') {
      dur();
      Serial.println("SENSOR HATASI - ARAC DURDU!");
    }
    Serial.print("GECERSIZ OLCUM: ");
    Serial.print(mesafeMM);
    if (zamanAsimi) Serial.print(" | TIMEOUT");
    Serial.println();
    return;
  }

  mesafeCM = (mesafeMM > 2000) ? 250.0f : (mesafeMM / 10.0f);
  sensorGecerli = true;
  sonGecerliOlcum = millis();

  if (mesafeCM <= DURMA_MESAFESI) {
    if (aktifKomut != 'X') {
      dur();
      Serial.print("ENGEL ALGILANDI: ");
      Serial.print(mesafeCM, 1);
      Serial.println(" cm - ARAC DURDU!");
    }
    return;
  }

  if (aktifKomut != 'X') {
    int yeniSol = mesafeyeGoreOlcekle(istenenSolPWM);
    int yeniSag = mesafeyeGoreOlcekle(istenenSagPWM);
    if (yeniSol != aktifSolPWM || yeniSag != aktifSagPWM) {
      fizikselMotorSur(yeniSol, yeniSag);
      aktifSolPWM = yeniSol;
      aktifSagPWM = yeniSag;
    }
  }
}

void tekKarakterKomutIsle(char komut) {
  komut = toupper(komut);
  if (komut == 'X') {
    dur();
    Serial.println("MANUEL DUR!");
    return;
  }
  if (komut != 'W' && komut != 'S' && komut != 'A' && komut != 'D') return;

  if (!sensorGuvenli()) {
    dur();
    Serial.println("HAREKET ENGELLENDI!");
    return;
  }

  sonKomutZamani = millis();
  int icHiz = (int)roundf(NORMAL_HIZ * 0.35f);

  switch (komut) {
    case 'W': pwmUygula('W', NORMAL_HIZ, NORMAL_HIZ); break;
    case 'S': pwmUygula('S', -NORMAL_HIZ, -NORMAL_HIZ); break;
    case 'A': pwmUygula('A', icHiz, NORMAL_HIZ); break;      // Sola yumusak donus
    case 'D': pwmUygula('D', NORMAL_HIZ, icHiz); break;      // Saga yumusak donus
  }
}

void satirKomutIsle(const String& satir) {
  if (satir.length() == 0) return;

  if (satir.length() == 1) {
    tekKarakterKomutIsle(satir[0]);
    return;
  }

  if (satir.startsWith("M,") || satir.startsWith("m,")) {
    if (!sensorGuvenli()) {
      dur();
      Serial.println("HAREKET ENGELLENDI!");
      return;
    }
    int virgul = satir.indexOf(',', 2);
    if (virgul > 2) {
      int sol = satir.substring(2, virgul).toInt();
      int sag = satir.substring(virgul + 1).toInt();
      sonKomutZamani = millis();
      pwmUygula('M', sol, sag);
    }
  }
}

void setup() {
  int pinler[] = {ENA, ENB, IN1, IN2, IN3, IN4};
  for (int pin : pinler) {
    digitalWrite(pin, LOW);
    pinMode(pin, OUTPUT);
  }
  dur();

  Serial.begin(115200);
  delay(1000);
  Serial.println("OTONOM RC ARAC - test.jetson.ino HAZIR (Pololu VL53L0X + M,sol,sag + WASD)");

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  sensor.setTimeout(500);
  if (!sensor.init()) {
    dur();
    Serial.println("HATA: VL53L0X BASLATILAMADI! MOTORLAR KAPALI!");
    while (true) { delay(1000); }
  }

  sensor.setSignalRateLimit(0.1);
  sensor.setVcselPulsePeriod(VL53L0X::VcselPeriodPreRange, 18);
  sensor.setVcselPulsePeriod(VL53L0X::VcselPeriodFinalRange, 14);
  sensor.setMeasurementTimingBudget(50000);
  Serial.println("VL53L0X BASLATILDI (LONG RANGE)");

  mesafeOlc();
}

void loop() {
  if (millis() - sonOlcum >= OLCUM_ARALIGI) {
    mesafeOlc();
  }

  if (aktifKomut != 'X' && !sensorGuvenli()) {
    dur();
    Serial.println("GUVENLIK DURUSU!");
  }

  if (aktifKomut != 'X' && (millis() - sonKomutZamani > KOMUT_TIMEOUT_MS)) {
    dur();
    Serial.println("KOMUT ZAMAN ASIMI - DURDU!");
  }

  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      seriSatir.trim();
      satirKomutIsle(seriSatir);
      seriSatir = "";
    } else {
      if (seriSatir.length() == 0 && (toupper(c) == 'W' || toupper(c) == 'S' || toupper(c) == 'A' || toupper(c) == 'D' || toupper(c) == 'X')) {
        tekKarakterKomutIsle(c);
        continue;
      }
      if (seriSatir.length() < 24) seriSatir += c;
    }
  }

  if (millis() - sonYazdirma >= YAZDIRMA_ARALIGI) {
    sonYazdirma = millis();
    if (sensorGecerli) {
      Serial.print("Mesafe: ");
      Serial.print(mesafeCM, 1);
      Serial.print(" cm | PWM L/R: ");
      Serial.print(aktifSolPWM);
      Serial.print("/");
      Serial.print(aktifSagPWM);
      Serial.print(" | Komut: ");
      Serial.println(aktifKomut);
    } else {
      Serial.println("SENSOR VERISI GECERSIZ!");
    }
  }
}
