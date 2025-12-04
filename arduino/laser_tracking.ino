/*
 * Laser Tracking Controller
 * -------------------------
 * This sketch controls two sets of 2-axis servo gimbals (Primary and Secondary) 
 * and a Laser module via serial commands.
 *
 * Protocol:
 * The controller listens for ASCII strings terminated by a newline '\n'.
 * Format: "[PREFIX]AXB\n"
 * 
 * Parameters:
 * - A: Alpha Angle (X-axis / Pan) in degrees (0-180)
 * - B: Beta Angle (Y-axis / Tilt) in degrees (0-180)
 * - X: Separator character 'X'
 * 
 * Primary Channel (Default):
 * - Format: "AXB\n"
 * - Example: "135X10\n" -> Sets Primary Pan to 135, Primary Tilt to 10
 * 
 * Secondary Channel:
 * - Prefix: "S2:"
 * - Format: "S2:AXB\n"
 * - Example: "S2:90X45\n" -> Sets Secondary Pan to 90, Secondary Tilt to 45
 *
 * Hardware Pinout (Configurable):
 * - Primary Pan Servo:  Pin 9
 * - Primary Tilt Servo: Pin 10
 * - Secondary Pan Servo: Pin A4 (Optional)
 * - Secondary Tilt Servo: Pin A5 (Optional)
 * - Laser Control:       Pin 12 (Held HIGH to keep laser on)
 * 
 * Notes:
 * - Baud Rate: 9600
 * - Input Buffer: 32 bytes
 * - Safety: Servos are initialized to center (90, 90) on startup.
 */

#include <Servo.h>

// --- Configuration ---

// Primary Gimbal Pins
const int PIN_PRIMARY_PAN  = 9;
const int PIN_PRIMARY_TILT = 10;

// Secondary Gimbal Pins (referenced as A4/A5 in Python comments)
const int PIN_SECONDARY_PAN  = A4;
const int PIN_SECONDARY_TILT = A5;

// Laser Pin
const int PIN_LASER = 12;

// Default / Safe Angles
const int ANGLE_CENTER_PAN  = 90;
const int ANGLE_CENTER_TILT = 90;

// Serial Configuration
const long BAUD_RATE = 9600;
const char CMD_SEPARATOR = 'X';
const char CMD_TERMINATOR = '\n';
const String SEC_PREFIX = "S2:";

// --- Globals ---

Servo primaryPan;
Servo primaryTilt;
Servo secondaryPan;
Servo secondaryTilt;

String inputString = "";      // A String to hold incoming data
bool stringComplete = false;  // Whether the string is complete

void setup() {
  // Initialize Serial Communication
  Serial.begin(BAUD_RATE);
  
  // Reserve 200 bytes for the inputString:
  inputString.reserve(200);

  // -- Initialize Hardware --

  // Attach Primary Servos
  primaryPan.attach(PIN_PRIMARY_PAN);
  primaryTilt.attach(PIN_PRIMARY_TILT);

  // Attach Secondary Servos
  secondaryPan.attach(PIN_SECONDARY_PAN);
  secondaryTilt.attach(PIN_SECONDARY_TILT);

  // Initialize Laser
  pinMode(PIN_LASER, OUTPUT);
  digitalWrite(PIN_LASER, HIGH); // Turn laser ON by default

  // Move to Home Position
  primaryPan.write(ANGLE_CENTER_PAN);
  primaryTilt.write(ANGLE_CENTER_TILT);
  secondaryPan.write(ANGLE_CENTER_PAN);
  secondaryTilt.write(ANGLE_CENTER_TILT);

  // Initial debug output
  Serial.println("Laser Tracking System Ready");
  Serial.println("Waiting for commands...");
}

void loop() {
  // Process command when newline arrives
  if (stringComplete) {
    processCommand(inputString);
    
    // Clear the string:
    inputString = "";
    stringComplete = false;
  }
}

/*
  SerialEvent occurs whenever a new data comes in the hardware serial RX.
  This method is often run between each time loop() runs, so using delay 
  inside loop can delay response. Multiple bytes of data may be available.
*/
void serialEvent() {
  while (Serial.available()) {
    // get the new byte:
    char inChar = (char)Serial.read();
    // add it to the inputString:
    inputString += inChar;
    // if the incoming character is a newline, set a flag so the main loop can
    // do something about it:
    if (inChar == CMD_TERMINATOR) {
      stringComplete = true;
    }
  }
}

/**
 * Parses and executes the command string.
 * Expected syntax: "[S2:]<AngleA>X<AngleB>\n"
 */
void processCommand(String command) {
  command.trim(); // Remove whitespace/newline
  
  if (command.length() == 0) return;

  bool isSecondary = false;
  
  // Check for Secondary Channel Prefix
  if (command.startsWith(SEC_PREFIX)) {
    isSecondary = true;
    // Remove prefix for parsing
    command = command.substring(SEC_PREFIX.length());
  }

  // Find the separator
  int sepIndex = command.indexOf(CMD_SEPARATOR);
  
  if (sepIndex == -1) {
    // Serial.println("Error: Invalid format (No separator)");
    return;
  }

  // Parse Integers
  String strA = command.substring(0, sepIndex);
  String strB = command.substring(sepIndex + 1);
  
  int angleA = strA.toInt();
  int angleB = strB.toInt();

  // Constrain angles to safe servo limits (0-180)
  angleA = constrain(angleA, 0, 180);
  angleB = constrain(angleB, 0, 180);

  // Actuate Servos
  if (isSecondary) {
    secondaryPan.write(angleA);
    secondaryTilt.write(angleB);
    // Optional: Feedback
    // Serial.print("SEC -> P:"); Serial.print(angleA); Serial.print(" T:"); Serial.println(angleB);
  } else {
    primaryPan.write(angleA);
    primaryTilt.write(angleB);
    // Optional: Feedback
    // Serial.print("PRI -> P:"); Serial.print(angleA); Serial.print(" T:"); Serial.println(angleB);
  }
}
