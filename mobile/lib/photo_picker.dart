import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

/// A photo the patient took or chose.
class PickedPhoto {
  const PickedPhoto(this.bytes, this.name);

  final Uint8List bytes;
  final String name;
}

/// The camera is missing (e.g. on a simulator) or the app may not use it.
class CameraUnavailable implements Exception {
  const CameraUnavailable();
}

/// Takes or chooses a photo. An interface, so tests can hand the form a photo.
abstract class PhotoPicker {
  /// Null when the patient cancelled.
  Future<PickedPhoto?> pick({required bool camera});
}

class DevicePhotoPicker implements PhotoPicker {
  DevicePhotoPicker([ImagePicker? picker]) : _picker = picker ?? ImagePicker();

  final ImagePicker _picker;

  @override
  Future<PickedPhoto?> pick({required bool camera}) async {
    final XFile? file;
    try {
      // The API wants JPEG or PNG of at most 10 MB, longest side about 2000 px, quality about 90.
      // With these settings iOS also turns HEIC photos into JPEG.
      file = await _picker.pickImage(
        source: camera ? ImageSource.camera : ImageSource.gallery,
        maxWidth: 2000,
        maxHeight: 2000,
        imageQuality: 90,
        requestFullMetadata: false,
      );
    } on PlatformException catch (e) {
      if (camera) throw const CameraUnavailable();
      throw Exception('Could not open the photo: ${e.code}');
    }
    if (file == null) return null;
    return PickedPhoto(await file.readAsBytes(), file.name);
  }
}

/// JPEG starts with FF D8 FF, PNG with 89 50 4E 47; the server takes nothing else.
bool isJpegOrPng(Uint8List bytes) {
  if (bytes.length >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) return true;
  return bytes.length >= 4 && bytes[0] == 0x89 && bytes[1] == 0x50 && bytes[2] == 0x4E && bytes[3] == 0x47;
}
