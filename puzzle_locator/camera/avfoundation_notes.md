# macOS Continuity Camera Notes

## Prerequisites

For Continuity Camera to work on macOS:

1. **Same Apple Account**: iPhone and Mac must be signed into the same Apple ID
2. **Proximity**: Devices should be within 10m (30ft) of each other
3. **Connectivity**: Wi-Fi and Bluetooth must be enabled
4. **macOS Version**: Requires macOS Ventura (13.0) or later
5. **iPhone Model**: Requires iPhone XR or later

## OpenCV Configuration

This implementation uses `cv2.CAP_AVFOUNDATION` backend on macOS, which should automatically detect Continuity Camera when available.

## App Bundle Requirements (if packaging as .app)

If you package this as a macOS app bundle, you'll need to add to `Info.plist`:

```xml
<key>NSCameraUsageDescription</key>
<string>This app needs camera access to capture puzzle pieces.</string>

<key>NSCameraUseContinuityCameraDeviceType</key>
<true/>
```

## Troubleshooting

If Continuity Camera doesn't appear:

1. Check that iPhone is unlocked and nearby
2. Verify same Apple ID on both devices
3. Try disconnecting and reconnecting iPhone
4. Check System Settings > Privacy & Security > Camera permissions
5. Restart both devices if issues persist

## Testing Without Continuity Camera

You can test with any USB webcam or built-in Mac camera by selecting a different device index.

