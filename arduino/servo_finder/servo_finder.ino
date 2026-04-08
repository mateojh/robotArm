#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pwm40 = Adafruit_PWMServoDriver(0x40);
Adafruit_PWMServoDriver pwm60 = Adafruit_PWMServoDriver(0x60);

const int NUM_SERVOS = 6;
const int STEP = 5;
const int BIG_STEP = 20;
const int ABS_MIN = 100;
const int ABS_MAX = 600;

struct ServoSlot {
  uint8_t board;
  uint8_t channel;
  int pulse;
};

ServoSlot servos[NUM_SERVOS] = {
  {0x40, 12, 320},
  {0x40, 14, 320},
  {0x40, 15, 320},
  {0x60, 12, 320},
  {0x60, 14, 320},
  {0x60, 15, 320}
};

int activeIndex = 0;

Adafruit_PWMServoDriver* getDriver(uint8_t board) {
  if (board == 0x40) {
    return &pwm40;
  }
  return &pwm60;
}

int clampPulse(int pulse) {
  if (pulse < ABS_MIN) pulse = ABS_MIN;
  if (pulse > ABS_MAX) pulse = ABS_MAX;
  return pulse;
}

void printHelp() {
  Serial.println();
  Serial.println("Commands:");
  Serial.println("  list               -> list all servos");
  Serial.println("  sel <index>        -> select servo by index (0 to 5)");
  Serial.println("  use <board> <ch>   -> select servo by board/channel");
  Serial.println("  +                  -> active servo up small step");
  Serial.println("  -                  -> active servo down small step");
  Serial.println("  ++                 -> active servo up big step");
  Serial.println("  --                 -> active servo down big step");
  Serial.println("  set <pulse>        -> set active servo to exact pulse");
  Serial.println("  c                  -> resend active servo current pulse");
  Serial.println("  off                -> turn off active servo");
  Serial.println("  alloff             -> turn off all servos");
  Serial.println("  s                  -> print active servo status");
  Serial.println("  h                  -> print help");
  Serial.println();
}

void printServo(int i) {
  Serial.print("[");
  Serial.print(i);
  Serial.print("] Board 0x");
  Serial.print(servos[i].board, HEX);
  Serial.print(" | Ch ");
  Serial.print(servos[i].channel);
  Serial.print(" | Pulse ");
  Serial.print(servos[i].pulse);

  if (i == activeIndex) {
    Serial.print("  <- ACTIVE");
  }

  Serial.println();
}

void listServos() {
  Serial.println();
  for (int i = 0; i < NUM_SERVOS; i++) {
    printServo(i);
  }
  Serial.println();
}

void printActiveStatus() {
  Serial.print("Active servo -> ");
  printServo(activeIndex);
}

void sendPulseToIndex(int index, int pulse) {
  pulse = clampPulse(pulse);
  servos[index].pulse = pulse;

  Adafruit_PWMServoDriver* driver = getDriver(servos[index].board);
  driver->setPWM(servos[index].channel, 0, pulse);

  Serial.print("Commanded -> Board 0x");
  Serial.print(servos[index].board, HEX);
  Serial.print(" | Ch ");
  Serial.print(servos[index].channel);
  Serial.print(" | Pulse ");
  Serial.println(servos[index].pulse);
}

void sendActivePulse(int pulse) {
  sendPulseToIndex(activeIndex, pulse);
}

void activeOff() {
  Adafruit_PWMServoDriver* driver = getDriver(servos[activeIndex].board);
  driver->setPWM(servos[activeIndex].channel, 0, 0);

  Serial.print("OFF -> Board 0x");
  Serial.print(servos[activeIndex].board, HEX);
  Serial.print(" | Ch ");
  Serial.println(servos[activeIndex].channel);
}

void allOff() {
  for (int i = 0; i < NUM_SERVOS; i++) {
    Adafruit_PWMServoDriver* driver = getDriver(servos[i].board);
    driver->setPWM(servos[i].channel, 0, 0);
  }
  Serial.println("All servos turned OFF");
}

int findServoIndex(uint8_t board, uint8_t channel) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (servos[i].board == board && servos[i].channel == channel) {
      return i;
    }
  }
  return -1;
}

void selectByIndex(int index) {
  if (index < 0 || index >= NUM_SERVOS) {
    Serial.println("Invalid index");
    return;
  }

  activeIndex = index;
  Serial.println("Active servo changed");
  printActiveStatus();
}

void selectByBoardChannel(uint8_t board, uint8_t channel) {
  int index = findServoIndex(board, channel);

  if (index == -1) {
    Serial.println("Servo not found in active list");
    return;
  }

  activeIndex = index;
  Serial.println("Active servo changed");
  printActiveStatus();
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  Wire.begin();

  pwm40.begin();
  pwm60.begin();

  pwm40.setPWMFreq(50);
  pwm60.setPWMFreq(50);

  Serial.println("Multi-servo min/max finder started");
  printHelp();
  listServos();
  printActiveStatus();

  sendActivePulse(servos[activeIndex].pulse);
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd == "+") {
      sendActivePulse(servos[activeIndex].pulse + STEP);
    }
    else if (cmd == "-") {
      sendActivePulse(servos[activeIndex].pulse - STEP);
    }
    else if (cmd == "++") {
      sendActivePulse(servos[activeIndex].pulse + BIG_STEP);
    }
    else if (cmd == "--") {
      sendActivePulse(servos[activeIndex].pulse - BIG_STEP);
    }
    else if (cmd == "c") {
      sendActivePulse(servos[activeIndex].pulse);
    }
    else if (cmd == "off") {
      activeOff();
    }
    else if (cmd == "alloff") {
      allOff();
    }
    else if (cmd == "s") {
      printActiveStatus();
    }
    else if (cmd == "list") {
      listServos();
    }
    else if (cmd == "h") {
      printHelp();
    }
    else if (cmd.startsWith("sel ")) {
      int index = cmd.substring(4).toInt();
      selectByIndex(index);
    }
    else if (cmd.startsWith("set ")) {
      int pulse = cmd.substring(4).toInt();
      sendActivePulse(pulse);
    }
    else if (cmd.startsWith("use ")) {
      int boardInt = 0;
      int channelInt = 0;

      int parsed = sscanf(cmd.c_str(), "use %d %d", &boardInt, &channelInt);

      if (parsed == 2) {
        selectByBoardChannel((uint8_t)boardInt, (uint8_t)channelInt);
      } else {
        Serial.println("Invalid use command. Example: use 40 12");
      }
    }
    else {
      Serial.println("Unknown command. Type h for help.");
    }
  }
}
