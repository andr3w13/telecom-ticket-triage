# Покрытие базы знаний (KB)

> Файл сгенерирован командой `build-kb` из `kb/source/*.yaml`. Не редактируйте его вручную:
> правьте YAML и перезапустите `python -m triage.cli build-kb` (или `run_build_kb()`).

- Статей: **102**; опираются на корпус (`basis: corpus`): **77**, на общие знания (`basis: general`): **25**.
- Покрыто sub-intent: **42 / 42** (все, кроме `other/*`).
- `basis: corpus` — симптомы и шаги взяты из реальных реплик клиентов и советов агентов корпуса talkmap (без PII); `general` — общие знания о поддержке мобильной связи.

## Таблица sub-intent → статьи

| intent | sub_intent | статьи |
|---|---|---|
| `network_coverage` | `no_signal` | KB-001 No service or "SOS only" on the phone |
| `network_coverage` | `weak_signal_area` | KB-002 Weak signal or poor reception in a specific area<br>KB-005 5G not showing or phone stuck on 4G/LTE<br>KB-006 Poor signal indoors at home or in the office |
| `network_coverage` | `outage` | KB-003 Check for and report a network outage<br>KB-004 Service credit after a long network outage |
| `call_quality` | `dropped_calls` | KB-007 Calls keep dropping<br>KB-008 Calls drop when moving between Wi-Fi and the mobile network |
| `call_quality` | `poor_audio` | KB-009 Poor call audio: static, echo, robotic or choppy voice<br>KB-010 The other person cannot hear me, or I cannot hear them |
| `call_quality` | `cannot_call` | KB-011 Cannot make outgoing calls<br>KB-012 Incoming calls go straight to voicemail or do not ring<br>KB-013 Cannot call international numbers |
| `mobile_data` | `no_internet` | KB-014 Mobile data not working<br>KB-015 Mobile data works only in some apps |
| `mobile_data` | `slow_speed` | KB-016 Slow mobile data speeds<br>KB-017 Data slowed down after using the high-speed allowance (throttling) |
| `mobile_data` | `apn_settings` | KB-018 Set up the Union Mobile APN settings |
| `mobile_data` | `data_limit` | KB-017 Data slowed down after using the high-speed allowance (throttling)<br>KB-019 Check data usage and set data alerts<br>KB-020 Buy extra data: Data Boost and data packs<br>KB-021 Reduce mobile data usage |
| `messaging` | `sms_not_sent` | KB-022 Text messages fail to send<br>KB-023 Cannot text international numbers |
| `messaging` | `sms_not_received` | KB-024 Not receiving text messages<br>KB-025 Not receiving verification codes or short-code texts |
| `messaging` | `mms` | KB-026 Picture and group messages (MMS) not sending or downloading |
| `billing` | `unexpected_charge` | KB-027 Unrecognized charge on the bill<br>KB-028 Data overage charge on the bill<br>KB-029 Charged for a feature or subscription you did not order<br>KB-030 Suspicious or fraudulent charges on the account |
| `billing` | `bill_explanation` | KB-031 How to read your Union Mobile bill<br>KB-032 First bill or bill after a plan change is higher (prorated charges)<br>KB-033 Taxes, surcharges and fees on the bill |
| `billing` | `refund` | KB-029 Charged for a feature or subscription you did not order<br>KB-034 Request a refund or account credit<br>KB-035 Charged twice for the same bill or payment<br>KB-036 Refund of the remaining balance after cancelling service |
| `payment` | `payment_failed` | KB-037 Card payment declined or failed<br>KB-038 Payment made but not showing on the account<br>KB-039 Overdue balance and service suspended for non-payment<br>KB-041 AutoPay payment failed<br>KB-045 Update the saved payment method |
| `payment` | `autopay` | KB-040 Set up AutoPay<br>KB-041 AutoPay payment failed<br>KB-042 Turn off AutoPay or change the AutoPay payment date<br>KB-045 Update the saved payment method |
| `payment` | `top_up` | KB-043 Top up a prepaid account<br>KB-044 Top-up not added to the prepaid balance |
| `plan_change` | `upgrade` | KB-046 Upgrade to a bigger plan<br>KB-047 Phone upgrade eligibility and trade-in |
| `plan_change` | `downgrade` | KB-048 Downgrade to a cheaper plan |
| `plan_change` | `add_on` | KB-049 Add or remove an add-on<br>KB-050 Add a new line to a family plan |
| `plan_change` | `plan_info` | KB-051 Compare plans and check what your plan includes<br>KB-052 Data-only plans for tablets, hotspots and smartwatches<br>KB-053 How data rollover works<br>KB-054 Discounts and promotions: check eligibility |
| `roaming` | `activate_roaming` | KB-055 Turn on international roaming before you travel<br>KB-056 Travel passes and roaming rates by country |
| `roaming` | `roaming_not_working` | KB-057 Phone has no service abroad<br>KB-058 Mobile data not working abroad |
| `roaming` | `roaming_charges` | KB-056 Travel passes and roaming rates by country<br>KB-059 Unexpected roaming charges on the bill<br>KB-060 Avoid high roaming charges |
| `sim_esim` | `activation` | KB-061 Activate a new Union Mobile SIM card<br>KB-062 New SIM or line not activating<br>KB-067 Set up an eSIM on your phone |
| `sim_esim` | `replacement` | KB-063 Replace a damaged or lost SIM card<br>KB-064 "No SIM" or "SIM not detected" error |
| `sim_esim` | `puk_locked` | KB-065 SIM locked: wrong PIN entered and PUK code required<br>KB-066 Turn the SIM PIN on or off, or change it |
| `sim_esim` | `esim_transfer` | KB-067 Set up an eSIM on your phone<br>KB-068 Move an eSIM to a new phone<br>KB-069 eSIM deleted or not working after a phone reset |
| `account` | `personal_data` | KB-070 Update name, address or email on the account<br>KB-071 Change your phone number<br>KB-072 Protect your account and personal data |
| `account` | `access_pin` | KB-073 Forgot or reset the account PIN<br>KB-074 Cannot sign in to the Union Mobile app or My Account<br>KB-075 Sign-in verification code not received |
| `account` | `ownership` | KB-076 Transfer ownership of a line to another person<br>KB-077 Add or remove an authorized user |
| `account` | `cancellation` | KB-078 Cancel Union Mobile service<br>KB-079 Temporarily suspend service instead of cancelling |
| `device_support` | `settings` | KB-088 Install a software update on the phone<br>KB-089 Reset network settings<br>KB-090 Turn on Wi-Fi Calling<br>KB-091 Set up call forwarding and call waiting<br>KB-092 Block spam calls and unwanted texts<br>KB-093 Unlock your phone to use another carrier's SIM |
| `device_support` | `voicemail` | KB-080 Set up voicemail<br>KB-081 Voicemail not working or voicemail password forgotten<br>KB-082 Change the voicemail greeting |
| `device_support` | `hotspot` | KB-083 Turn on mobile hotspot (tethering)<br>KB-084 Hotspot connected but devices have no internet |
| `device_support` | `new_device_setup` | KB-085 Set up a new phone on Union Mobile<br>KB-086 Transfer contacts, photos and data to a new phone<br>KB-087 Check if a phone is compatible or unlocked (IMEI) |
| `number_porting` | `port_in` | KB-094 Bring your number to Union Mobile (port-in)<br>KB-095 Number transfer (port-in) delayed or rejected |
| `number_porting` | `port_out` | KB-096 Get a transfer PIN to move your number to another carrier (port-out)<br>KB-097 Final bill after moving your number to another carrier |
| `lost_stolen` | `block_sim` | KB-098 Report a lost or stolen phone and suspend the line<br>KB-101 Restore service after a lost phone is found or replaced<br>KB-102 Suspected SIM swap or account takeover |
| `lost_stolen` | `device_blocking` | KB-099 Locate, lock or erase a lost phone<br>KB-100 Block a stolen phone by IMEI |

## Все статьи

| kb_id | title | intent | sub_intents | basis |
|---|---|---|---|---|
| KB-001 | No service or "SOS only" on the phone | `network_coverage` | no_signal | corpus |
| KB-002 | Weak signal or poor reception in a specific area | `network_coverage` | weak_signal_area | corpus |
| KB-003 | Check for and report a network outage | `network_coverage` | outage | corpus |
| KB-004 | Service credit after a long network outage | `network_coverage` | outage | corpus |
| KB-005 | 5G not showing or phone stuck on 4G/LTE | `network_coverage` | weak_signal_area | corpus |
| KB-006 | Poor signal indoors at home or in the office | `network_coverage` | weak_signal_area | general |
| KB-007 | Calls keep dropping | `call_quality` | dropped_calls | corpus |
| KB-008 | Calls drop when moving between Wi-Fi and the mobile network | `call_quality` | dropped_calls | general |
| KB-009 | Poor call audio: static, echo, robotic or choppy voice | `call_quality` | poor_audio | corpus |
| KB-010 | The other person cannot hear me, or I cannot hear them | `call_quality` | poor_audio | corpus |
| KB-011 | Cannot make outgoing calls | `call_quality` | cannot_call | corpus |
| KB-012 | Incoming calls go straight to voicemail or do not ring | `call_quality` | cannot_call | corpus |
| KB-013 | Cannot call international numbers | `call_quality` | cannot_call | corpus |
| KB-014 | Mobile data not working | `mobile_data` | no_internet | corpus |
| KB-015 | Mobile data works only in some apps | `mobile_data` | no_internet | general |
| KB-016 | Slow mobile data speeds | `mobile_data` | slow_speed | corpus |
| KB-017 | Data slowed down after using the high-speed allowance (throttling) | `mobile_data` | data_limit, slow_speed | corpus |
| KB-018 | Set up the Union Mobile APN settings | `mobile_data` | apn_settings | corpus |
| KB-019 | Check data usage and set data alerts | `mobile_data` | data_limit | corpus |
| KB-020 | Buy extra data: Data Boost and data packs | `mobile_data` | data_limit | corpus |
| KB-021 | Reduce mobile data usage | `mobile_data` | data_limit | corpus |
| KB-022 | Text messages fail to send | `messaging` | sms_not_sent | corpus |
| KB-023 | Cannot text international numbers | `messaging` | sms_not_sent | corpus |
| KB-024 | Not receiving text messages | `messaging` | sms_not_received | corpus |
| KB-025 | Not receiving verification codes or short-code texts | `messaging` | sms_not_received | corpus |
| KB-026 | Picture and group messages (MMS) not sending or downloading | `messaging` | mms | corpus |
| KB-027 | Unrecognized charge on the bill | `billing` | unexpected_charge | corpus |
| KB-028 | Data overage charge on the bill | `billing` | unexpected_charge | corpus |
| KB-029 | Charged for a feature or subscription you did not order | `billing` | unexpected_charge, refund | corpus |
| KB-030 | Suspicious or fraudulent charges on the account | `billing` | unexpected_charge | corpus |
| KB-031 | How to read your Union Mobile bill | `billing` | bill_explanation | general |
| KB-032 | First bill or bill after a plan change is higher (prorated charges) | `billing` | bill_explanation | corpus |
| KB-033 | Taxes, surcharges and fees on the bill | `billing` | bill_explanation | general |
| KB-034 | Request a refund or account credit | `billing` | refund | corpus |
| KB-035 | Charged twice for the same bill or payment | `billing` | refund | general |
| KB-036 | Refund of the remaining balance after cancelling service | `billing` | refund | corpus |
| KB-037 | Card payment declined or failed | `payment` | payment_failed | corpus |
| KB-038 | Payment made but not showing on the account | `payment` | payment_failed | general |
| KB-039 | Overdue balance and service suspended for non-payment | `payment` | payment_failed | corpus |
| KB-040 | Set up AutoPay | `payment` | autopay | corpus |
| KB-041 | AutoPay payment failed | `payment` | autopay, payment_failed | corpus |
| KB-042 | Turn off AutoPay or change the AutoPay payment date | `payment` | autopay | general |
| KB-043 | Top up a prepaid account | `payment` | top_up | corpus |
| KB-044 | Top-up not added to the prepaid balance | `payment` | top_up | general |
| KB-045 | Update the saved payment method | `payment` | autopay, payment_failed | general |
| KB-046 | Upgrade to a bigger plan | `plan_change` | upgrade | corpus |
| KB-047 | Phone upgrade eligibility and trade-in | `plan_change` | upgrade | corpus |
| KB-048 | Downgrade to a cheaper plan | `plan_change` | downgrade | corpus |
| KB-049 | Add or remove an add-on | `plan_change` | add_on | corpus |
| KB-050 | Add a new line to a family plan | `plan_change` | add_on | corpus |
| KB-051 | Compare plans and check what your plan includes | `plan_change` | plan_info | corpus |
| KB-052 | Data-only plans for tablets, hotspots and smartwatches | `plan_change` | plan_info | corpus |
| KB-053 | How data rollover works | `plan_change` | plan_info | corpus |
| KB-054 | Discounts and promotions: check eligibility | `plan_change` | plan_info | corpus |
| KB-055 | Turn on international roaming before you travel | `roaming` | activate_roaming | corpus |
| KB-056 | Travel passes and roaming rates by country | `roaming` | activate_roaming, roaming_charges | corpus |
| KB-057 | Phone has no service abroad | `roaming` | roaming_not_working | corpus |
| KB-058 | Mobile data not working abroad | `roaming` | roaming_not_working | corpus |
| KB-059 | Unexpected roaming charges on the bill | `roaming` | roaming_charges | corpus |
| KB-060 | Avoid high roaming charges | `roaming` | roaming_charges | corpus |
| KB-061 | Activate a new Union Mobile SIM card | `sim_esim` | activation | corpus |
| KB-062 | New SIM or line not activating | `sim_esim` | activation | general |
| KB-063 | Replace a damaged or lost SIM card | `sim_esim` | replacement | corpus |
| KB-064 | "No SIM" or "SIM not detected" error | `sim_esim` | replacement | general |
| KB-065 | SIM locked: wrong PIN entered and PUK code required | `sim_esim` | puk_locked | general |
| KB-066 | Turn the SIM PIN on or off, or change it | `sim_esim` | puk_locked | general |
| KB-067 | Set up an eSIM on your phone | `sim_esim` | activation, esim_transfer | general |
| KB-068 | Move an eSIM to a new phone | `sim_esim` | esim_transfer | general |
| KB-069 | eSIM deleted or not working after a phone reset | `sim_esim` | esim_transfer | general |
| KB-070 | Update name, address or email on the account | `account` | personal_data | corpus |
| KB-071 | Change your phone number | `account` | personal_data | corpus |
| KB-072 | Protect your account and personal data | `account` | personal_data | corpus |
| KB-073 | Forgot or reset the account PIN | `account` | access_pin | corpus |
| KB-074 | Cannot sign in to the Union Mobile app or My Account | `account` | access_pin | corpus |
| KB-075 | Sign-in verification code not received | `account` | access_pin | corpus |
| KB-076 | Transfer ownership of a line to another person | `account` | ownership | general |
| KB-077 | Add or remove an authorized user | `account` | ownership | general |
| KB-078 | Cancel Union Mobile service | `account` | cancellation | corpus |
| KB-079 | Temporarily suspend service instead of cancelling | `account` | cancellation | corpus |
| KB-080 | Set up voicemail | `device_support` | voicemail | corpus |
| KB-081 | Voicemail not working or voicemail password forgotten | `device_support` | voicemail | corpus |
| KB-082 | Change the voicemail greeting | `device_support` | voicemail | corpus |
| KB-083 | Turn on mobile hotspot (tethering) | `device_support` | hotspot | corpus |
| KB-084 | Hotspot connected but devices have no internet | `device_support` | hotspot | corpus |
| KB-085 | Set up a new phone on Union Mobile | `device_support` | new_device_setup | corpus |
| KB-086 | Transfer contacts, photos and data to a new phone | `device_support` | new_device_setup | corpus |
| KB-087 | Check if a phone is compatible or unlocked (IMEI) | `device_support` | new_device_setup | corpus |
| KB-088 | Install a software update on the phone | `device_support` | settings | corpus |
| KB-089 | Reset network settings | `device_support` | settings | corpus |
| KB-090 | Turn on Wi-Fi Calling | `device_support` | settings | corpus |
| KB-091 | Set up call forwarding and call waiting | `device_support` | settings | corpus |
| KB-092 | Block spam calls and unwanted texts | `device_support` | settings | corpus |
| KB-093 | Unlock your phone to use another carrier's SIM | `device_support` | settings | general |
| KB-094 | Bring your number to Union Mobile (port-in) | `number_porting` | port_in | general |
| KB-095 | Number transfer (port-in) delayed or rejected | `number_porting` | port_in | general |
| KB-096 | Get a transfer PIN to move your number to another carrier (port-out) | `number_porting` | port_out | corpus |
| KB-097 | Final bill after moving your number to another carrier | `number_porting` | port_out | general |
| KB-098 | Report a lost or stolen phone and suspend the line | `lost_stolen` | block_sim | corpus |
| KB-099 | Locate, lock or erase a lost phone | `lost_stolen` | device_blocking | corpus |
| KB-100 | Block a stolen phone by IMEI | `lost_stolen` | device_blocking | general |
| KB-101 | Restore service after a lost phone is found or replaced | `lost_stolen` | block_sim | general |
| KB-102 | Suspected SIM swap or account takeover | `lost_stolen` | block_sim | corpus |

## Темы, которых в KB специально НЕТ

На такие вопросы генератор должен **отказывать** и рекомендовать эскалацию на L2. Источник: `kb/source/not_covered.yaml` (большинство тем реально встречаются в корпусе). `nearest_intent` — какой intent, скорее всего, предскажет классификатор: retrieval найдёт статью этого intent, но она не отвечает на вопрос (hard negative для порога отказа).

| тема | nearest_intent | почему нет в KB | примеры запросов |
|---|---|---|---|
| Device insurance and damage claims | `device_support` | Insurance terms, deductibles and claim process are a separate product; agents transfer to the insurance partner. | «I'm calling to file a claim for my damaged device under my insurance plan.»<br>«How much is the deductible on my device protection plan if I crack my screen?» |
| Hardware repair (battery, charging port, screen, camera) | `device_support` | Hardware diagnosis and repair are done by repair centers; KB only says "refer to device repair". | «My phone's battery drains in two hours, can you replace it?»<br>«My charging port is loose and the phone doesn't charge properly.»<br>«The camera on my phone shows a black screen when I open it.» |
| Accessories and device purchase advice | `plan_change` | Product catalogue and stock change constantly; no stable instructions. | «Which gaming controller accessory works best with my phone?»<br>«Do you sell a battery case that fits the Galaxy S21?» |
| Third-party apps, games, streaming and cloud services | `mobile_data` | App-level problems (game bugs, cloud storage sync, music downloads) belong to the app developer, not to the operator. | «My game keeps freezing and has bugs while I play online.»<br>«I can't download songs for offline playback, it says there is not enough storage.»<br>«My cloud storage won't sync between my laptop and my phone.» |
| Contactless payments and mobile wallet | `payment` | NFC payments in stores are handled by the bank and wallet provider; this is not a payment of the Union Mobile bill. | «My contactless payments with my phone keep getting declined at the store.»<br>«Google Pay stopped working at the coffee shop.» |
| Cyber insurance and identity theft insurance policies | `account` | Insurance coverage questions are outside the support KB. | «Does my cyber insurance cover me if my data is stolen while I'm abroad?» |
| Power outages, streetlights and other non-telecom utilities | `network_coverage` | Not a telecom service; customer should contact the utility company. | «I'm calling to report a power outage at my house, it's been out for an hour.»<br>«There's a streetlight near my house that has been out for days.» |
| Home internet, fiber and router installation | `mobile_data` | Fixed broadband is not part of the mobile taxonomy. | «When can a technician install fiber internet in my apartment?»<br>«My home Wi-Fi router keeps rebooting, can you send a new one?» |
| Device financing terms and credit checks | `plan_change` | Credit decisions and financing contracts need the Sales/Credit team. | «Why was my credit check declined when I tried to finance a new phone?»<br>«Can I change my device payment plan from 24 to 36 months?» |
| Business services (device management, fleet policies, content filtering) | `account` | Business accounts have dedicated account managers and contracts. | «I need to set up content filtering on all our company phones.»<br>«How do I enroll our employees' devices in mobile device management?» |
| Parental controls and child safety settings | `device_support` | Not covered yet; needs a separate product article. | «How do I set up parental controls on my child's phone to block websites?» |
| Accessibility and assistive technology features | `device_support` | Device-specific accessibility features are not covered. | «I'm having trouble with screen reader features on my phone, can you help?»<br>«Do you have hearing aid compatible phones and settings for TTY?» |
| Emergency calling (911) failures | `call_quality` | Safety-critical; must always be escalated immediately, never answered from a draft. | «My phone couldn't call 911 during an emergency last night.» |
| Legal and law-enforcement requests (call records, subpoenas) | `account` | Handled only by the Legal team. | «My lawyer needs my call records from last year for a court case.» |
| Complaints about staff and formal complaint process | `other` | Complaints are logged and routed to Customer Relations, no troubleshooting steps exist. | «I want to file a formal complaint about the rude representative I spoke with yesterday.» |
| Store appointments, store hours and in-store repairs booking | `other` | Store data changes and is not in the KB. | «What time does the Union Mobile store downtown close on Sunday?» |
| GPS navigation and location apps | `device_support` | App and device location features are not operator services. | «My GPS navigation app shows the wrong location all the time.» |
| Recycling and disposal of old devices | `device_support` | Recycling programs are not in the KB. | «Does Union Mobile have a program to recycle my old broken phone?» |
| Smart home, IoT and connected sensors | `plan_change` | IoT connectivity products are outside the consumer KB. | «I use connected sensors to monitor my farm and they keep losing connection.» |
