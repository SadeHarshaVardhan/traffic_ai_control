// aide.ino — Traffic AI Arduino Controller
// ==========================================
// Arduino Uno | Baud: 9600
//
// PIN LAYOUT (original wiring — unchanged):
//   Road 1 : GREEN=2  RED=3
//   Road 2 : GREEN=4  RED=5
//   Road 3 : GREEN=6  RED=7
//   Road 4 : GREEN=8  RED=9
//
// SERIAL PROTOCOL (Python → Arduino):
//   "R<n>,<t>\n"  — Road n GREEN for t seconds  (n=1..4)
//   "ALL_RED\n"   — All roads RED
//
// ARDUINO REPLIES:
//   "READY\n"           — sent once on startup
//   "ACK R<n>,<t>\n"    — command accepted
//   "ERR\n"             — bad command or out-of-range

// ─── PIN DEFINITIONS ───────────────────────────────────────────
const int G1 = 2;
const int R1 = 3;

const int G2 = 4;
const int R2 = 5;

const int G3 = 6;
const int R3 = 7;

const int G4 = 8;
const int R4 = 9;


// ─── STATE MACHINE VARIABLES ───────────────────────────────────
enum SignalState { STATE_ALL_RED, STATE_GREEN };

SignalState   currentState    = STATE_ALL_RED;
int           activeRoad      = 0;
unsigned long greenStartMs    = 0;
unsigned long greenDurationMs = 0;

// ─── SERIAL INPUT BUFFER ───────────────────────────────────────
String inputBuffer = "";


// ─── HELPER: all roads RED ─────────────────────────────────────
void allRed()
{
  digitalWrite(G1, LOW);  digitalWrite(R1, HIGH);
  digitalWrite(G2, LOW);  digitalWrite(R2, HIGH);
  digitalWrite(G3, LOW);  digitalWrite(R3, HIGH);
  digitalWrite(G4, LOW);  digitalWrite(R4, HIGH);
}


// ─── HELPER: one road GREEN, others RED ────────────────────────
void setGreen(int road)
{
  // All RED first
  digitalWrite(G1, LOW);  digitalWrite(R1, HIGH);
  digitalWrite(G2, LOW);  digitalWrite(R2, HIGH);
  digitalWrite(G3, LOW);  digitalWrite(R3, HIGH);
  digitalWrite(G4, LOW);  digitalWrite(R4, HIGH);

  // Active road GREEN
  switch (road)
  {
    case 1: digitalWrite(G1, HIGH); digitalWrite(R1, LOW); break;
    case 2: digitalWrite(G2, HIGH); digitalWrite(R2, LOW); break;
    case 3: digitalWrite(G3, HIGH); digitalWrite(R3, LOW); break;
    case 4: digitalWrite(G4, HIGH); digitalWrite(R4, LOW); break;
    default: break;
  }
}


// ─── COMMAND HANDLER ───────────────────────────────────────────
void handleCommand(String cmd)
{
  cmd.trim();

  // ALL_RED command
  if (cmd == "ALL_RED")
  {
    allRed();
    activeRoad   = 0;
    currentState = STATE_ALL_RED;
    Serial.println("ACK ALL_RED");
    return;
  }

  // R<n>,<t> command
  if (cmd.length() >= 4 && cmd.charAt(0) == 'R')
  {
    int commaIdx = cmd.indexOf(',');
    if (commaIdx < 2) { Serial.println("ERR"); return; }

    int roadNum   = cmd.substring(1, commaIdx).toInt();
    int greenSecs = cmd.substring(commaIdx + 1).toInt();

    if (roadNum < 1 || roadNum > 4) { Serial.println("ERR"); return; }
    if (greenSecs <= 0)             { Serial.println("ERR"); return; }

    setGreen(roadNum);
    activeRoad       = roadNum;
    greenStartMs     = millis();
    greenDurationMs  = (unsigned long)greenSecs * 1000UL;
    currentState     = STATE_GREEN;

    Serial.print("ACK R");
    Serial.print(roadNum);
    Serial.print(",");
    Serial.println(greenSecs);
    return;
  }

  // Unknown
  Serial.println("ERR");
}


// ─── SETUP ─────────────────────────────────────────────────────
void setup()
{
  Serial.begin(9600);

  pinMode(G1, OUTPUT); pinMode(R1, OUTPUT);
  pinMode(G2, OUTPUT); pinMode(R2, OUTPUT);
  pinMode(G3, OUTPUT); pinMode(R3, OUTPUT);
  pinMode(G4, OUTPUT); pinMode(R4, OUTPUT);

  allRed();

  Serial.println("READY");
}


// ─── LOOP (non-blocking) ───────────────────────────────────────
void loop()
{
  // Read serial input line-by-line (non-blocking)
  while (Serial.available())
  {
    char ch = (char)Serial.read();
    if (ch == '\n')
    {
      if (inputBuffer.length() > 0)
      {
        handleCommand(inputBuffer);
        inputBuffer = "";
      }
    }
    else if (ch != '\r')
    {
      inputBuffer += ch;
    }
  }

  // State machine: auto-switch to RED when green time expires
  if (currentState == STATE_GREEN)
  {
    if (millis() - greenStartMs >= greenDurationMs)
    {
      allRed();
      activeRoad   = 0;
      currentState = STATE_ALL_RED;
    }
  }
}