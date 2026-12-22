// Simorgh site support. Visitors leave a message and get a ticket code; answers are written later
// and the visitor reads them with the same code. Messages live in a Google Sheet owned by the site owner.
// Deploy: Web app, execute as me, access: anyone. Run setup() once first.
const MAX = 2000;

function setup() {
  const p = PropertiesService.getScriptProperties();
  if (!p.getProperty('SHEET')) {
    const ss = SpreadsheetApp.create('Simorgh support');
    ss.getSheets()[0].appendRow(['id', 'time', 'name', 'message', 'reply', 'reply_time', 'page']);
    ss.getSheets()[0].setFrozenRows(1);
    p.setProperty('SHEET', ss.getId());
  }
  if (!p.getProperty('KEY')) p.setProperty('KEY', (Utilities.getUuid() + Utilities.getUuid()).replace(/-/g, ''));
  Logger.log('KEY ' + p.getProperty('KEY'));
  Logger.log('SHEET https://docs.google.com/spreadsheets/d/' + p.getProperty('SHEET'));
}

function sheet_() {
  return SpreadsheetApp.openById(PropertiesService.getScriptProperties().getProperty('SHEET')).getSheets()[0];
}

function out_(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}

// Trims, drops control characters, and stops text from being read as a spreadsheet formula.
function clip_(s, n) {
  s = String(s || '').replace(/[\u0000-\u0008\u000b-\u001f]/g, '').trim().slice(0, n);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

// Visitor reads a ticket: ?id=...
function doGet(e) {
  const id = String(e.parameter.id || '').slice(0, 20);
  if (!id) return out_({ok: false});
  const rows = sheet_().getDataRange().getValues();
  for (let i = 1; i < rows.length; i++) {
    if (rows[i][0] === id) {
      return out_({ok: true, message: rows[i][3], time: rows[i][1], reply: rows[i][4] || null, reply_time: rows[i][5] || null});
    }
  }
  return out_({ok: false});
}

function doPost(e) {
  let b;
  try { b = JSON.parse(e.postData.contents); } catch (_) { return out_({ok: false}); }
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    const sh = sheet_();
    if (b.action === 'ask') {
      const text = clip_(b.text, MAX);
      if (!text || b.website) return out_({ok: false});  // "website" is a hidden field only bots fill in
      const cache = CacheService.getScriptCache(), n = Number(cache.get('n') || 0);
      if (n >= 60) return out_({ok: false, busy: true});  // flood guard: about 60 new messages an hour
      cache.put('n', String(n + 1), 3600);
      const id = Utilities.getUuid().replace(/-/g, '').slice(0, 10);
      sh.appendRow([id, new Date().toISOString(), clip_(b.name, 60), text, '', '', clip_(b.page, 100)]);
      return out_({ok: true, id: id});
    }

    if (!b.key || b.key !== PropertiesService.getScriptProperties().getProperty('KEY')) return out_({ok: false});
    const rows = sh.getDataRange().getValues();
    if (b.action === 'pending') {
      return out_({ok: true, items: rows.slice(1).filter(r => r[0] && !r[4])
        .map(r => ({id: r[0], time: r[1], name: r[2], message: r[3], page: r[6]}))});
    }
    if (b.action === 'reply') {
      for (let i = 1; i < rows.length; i++) {
        if (rows[i][0] === b.id) {
          sh.getRange(i + 1, 5, 1, 2).setValues([[clip_(b.reply, 4000), new Date().toISOString()]]);
          return out_({ok: true});
        }
      }
    }
    return out_({ok: false});
  } finally {
    lock.releaseLock();
  }
}
