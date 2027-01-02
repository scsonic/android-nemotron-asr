-keep class com.scsonic.multihotasr.MnnAsrBridge { *; }
-keep class com.newasr.sdk.NativeAsrBridge { *; }
-keep class com.newasr.sdk.** { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}
