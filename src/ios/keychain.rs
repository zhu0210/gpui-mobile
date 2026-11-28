//! The iOS Keychain behind `Platform::{write,read,delete}_credentials`.
//!
//! One generic-password item per service (`kSecAttrService` = the `url` GPUI passes), holding
//! the username as its account and the secret as its data. Items open only on this device and
//! after its first unlock since boot (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`): they
//! survive app restarts, never go into backups or to another device, and stay readable for
//! work the app does in the background while the phone is locked.
//!
//! Raw `Security.framework` FFI over `core-foundation`, which this crate already uses.

use anyhow::{anyhow, Result};
use core_foundation::base::{CFType, CFTypeRef, OSStatus, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::data::CFData;
use core_foundation::dictionary::{CFDictionary, CFDictionaryRef};
use core_foundation::string::{CFString, CFStringRef};

#[link(name = "Security", kind = "framework")]
unsafe extern "C" {
    static kSecClass: CFStringRef;
    static kSecClassGenericPassword: CFStringRef;
    static kSecAttrService: CFStringRef;
    static kSecAttrAccount: CFStringRef;
    static kSecAttrAccessible: CFStringRef;
    static kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly: CFStringRef;
    static kSecValueData: CFStringRef;
    static kSecReturnData: CFStringRef;
    static kSecReturnAttributes: CFStringRef;
    static kSecMatchLimit: CFStringRef;
    static kSecMatchLimitOne: CFStringRef;

    fn SecItemAdd(attributes: CFDictionaryRef, result: *mut CFTypeRef) -> OSStatus;
    fn SecItemCopyMatching(query: CFDictionaryRef, result: *mut CFTypeRef) -> OSStatus;
    fn SecItemUpdate(query: CFDictionaryRef, attributes_to_update: CFDictionaryRef) -> OSStatus;
    fn SecItemDelete(query: CFDictionaryRef) -> OSStatus;
}

const ERR_SEC_SUCCESS: OSStatus = 0;
const ERR_SEC_ITEM_NOT_FOUND: OSStatus = -25300;

/// A Security constant as a dictionary key or value.
fn k(constant: CFStringRef) -> CFType {
    // SAFETY: the Security framework's constants are valid, immortal CFStrings.
    unsafe { CFString::wrap_under_get_rule(constant) }.into_CFType()
}

/// `kSecClass: kSecClassGenericPassword, kSecAttrService: service`, plus `extra`.
fn query(service: &str, extra: Vec<(CFType, CFType)>) -> CFDictionary<CFType, CFType> {
    // SAFETY: reading immutable constants exported by the Security framework.
    let mut pairs = unsafe {
        vec![
            (k(kSecClass), k(kSecClassGenericPassword)),
            (k(kSecAttrService), CFString::new(service).into_CFType()),
        ]
    };
    pairs.extend(extra);
    CFDictionary::from_CFType_pairs(&pairs)
}

fn check(what: &str, status: OSStatus) -> Result<()> {
    if status == ERR_SEC_SUCCESS {
        Ok(())
    } else {
        Err(anyhow!("Keychain {what} failed (OSStatus {status})"))
    }
}

/// Keeps `password` under `service` for `username`, replacing whatever the service held.
///
/// Updates the item in place and adds one only when there is none, so a failure at any point
/// leaves the previous credential intact; a write never deletes.
pub fn write(service: &str, username: &str, password: &[u8]) -> Result<()> {
    // SAFETY: reading immutable constants exported by the Security framework.
    let (account, data, accessible) = unsafe {
        (
            (k(kSecAttrAccount), CFString::new(username).into_CFType()),
            (k(kSecValueData), CFData::from_buffer(password).into_CFType()),
            (k(kSecAttrAccessible), k(kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly)),
        )
    };
    let changes = CFDictionary::from_CFType_pairs(&[account.clone(), data.clone(), accessible.clone()]);
    let q = query(service, Vec::new());
    // SAFETY: both dictionaries map Security keys to CF values.
    let status = unsafe { SecItemUpdate(q.as_concrete_TypeRef(), changes.as_concrete_TypeRef()) };
    if status != ERR_SEC_ITEM_NOT_FOUND {
        return check("update", status);
    }
    let attributes = query(service, vec![account, data, accessible]);
    // SAFETY: a dictionary of Security keys to CF values; a null result asks for nothing back.
    check("add", unsafe { SecItemAdd(attributes.as_concrete_TypeRef(), std::ptr::null_mut()) })
}

/// The username and secret kept under `service`, `None` when there is none.
pub fn read(service: &str) -> Result<Option<(String, Vec<u8>)>> {
    let yes = CFBoolean::true_value().into_CFType();
    // SAFETY: reading immutable constants exported by the Security framework.
    let (q, account_key, data_key) = unsafe {
        (
            query(
                service,
                vec![
                    (k(kSecReturnAttributes), yes.clone()),
                    (k(kSecReturnData), yes),
                    (k(kSecMatchLimit), k(kSecMatchLimitOne)),
                ],
            ),
            k(kSecAttrAccount),
            k(kSecValueData),
        )
    };
    let mut result: CFTypeRef = std::ptr::null();
    // SAFETY: the query maps Security keys to CF values and `result` is a valid out-pointer.
    let status = unsafe { SecItemCopyMatching(q.as_concrete_TypeRef(), &mut result) };
    if status == ERR_SEC_ITEM_NOT_FOUND {
        return Ok(None);
    }
    check("read", status)?;
    if result.is_null() {
        return Err(anyhow!("Keychain read returned no item"));
    }
    // SAFETY: SecItemCopyMatching follows the Create rule, so this takes its reference.
    let item = unsafe { CFType::wrap_under_create_rule(result) };
    let item = item
        .downcast_into::<CFDictionary>()
        .ok_or_else(|| anyhow!("Keychain item wasn't a dictionary"))?;
    // SAFETY: Security's attribute dictionaries hold CF objects for keys and values.
    let item: CFDictionary<CFType, CFType> =
        unsafe { CFDictionary::wrap_under_get_rule(item.as_concrete_TypeRef()) };
    let account = item
        .find(&account_key)
        .and_then(|v| v.downcast::<CFString>())
        .map(|s| s.to_string())
        .unwrap_or_default();
    let data = item
        .find(&data_key)
        .and_then(|v| v.downcast::<CFData>())
        .ok_or_else(|| anyhow!("Keychain item had no data"))?;
    Ok(Some((account, data.bytes().to_vec())))
}

/// Forgets whatever `service` holds; nothing held is not an error.
pub fn delete(service: &str) -> Result<()> {
    let q = query(service, Vec::new());
    // SAFETY: the query maps Security keys to CF values.
    let status = unsafe { SecItemDelete(q.as_concrete_TypeRef()) };
    if status == ERR_SEC_ITEM_NOT_FOUND {
        return Ok(());
    }
    check("delete", status)
}
